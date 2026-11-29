import os
import pickle
import re
import numpy as np
import torch.utils.data as data

from common.camera import normalize_screen_coordinates
from common.generator import ChunkedGenerator
from common.utils import deterministic_random


class Fusion_3dhp(data.Dataset):
    def __init__(self, opt, dataset, root_path, train=True):
        self.opt = opt
        self.data_type = opt.dataset
        self.train = train
        self.root_path = root_path

        self.train_list = opt.subjects_train.split(",")
        self.test_list = opt.subjects_test.split(",")
        self.action_filter = None if opt.actions == "*" else opt.actions.split(",")
        self.downsample = opt.downsample
        self.subset = opt.subset
        self.stride = opt.stride
        self.crop_uv = opt.crop_uv
        self.test_aug = opt.test_augmentation
        self.pad = opt.pad

        self.kps_left, self.kps_right = [4, 5, 6, 11, 12, 13], [1, 2, 3, 14, 15, 16]
        self.joints_left, self.joints_right = [4, 5, 6, 11, 12, 13], [1, 2, 3, 14, 15, 16]
        self.require_camera_params = bool((not train) and opt.test_time_optimization)
        self.camera_intrinsics = self._load_camera_intrinsics()

        if self.require_camera_params and self.camera_intrinsics is None:
            raise ValueError(
                "MPI-INF-3DHP test-time optimization requires real camera intrinsics. "
                "Please provide --mpi3dhp_intrinsic_path or include intrinsics in data_2d_3dhp.npz metadata."
            )

        if self.train:
            self.keypoints = self.prepare_data(dataset, self.train_list)
            self.cameras_train, self.poses_train, self.poses_train_2d = self.fetch(
                dataset, self.train_list, subset=self.subset
            )
            self.generator = ChunkedGenerator(
                opt.batch_size // opt.stride,
                self.cameras_train,
                self.poses_train,
                self.poses_train_2d,
                self.stride,
                pad=self.pad,
                augment=opt.data_augmentation,
                reverse_aug=opt.reverse_augmentation,
                kps_left=self.kps_left,
                kps_right=self.kps_right,
                joints_left=self.joints_left,
                joints_right=self.joints_right,
                out_all=opt.out_all,
            )
            print("INFO: Training on {} frames".format(self.generator.num_frames()))
        else:
            self.keypoints = self.prepare_data(dataset, self.test_list)
            self.cameras_test, self.poses_test, self.poses_test_2d = self.fetch(
                dataset, self.test_list, subset=self.subset
            )
            self.generator = ChunkedGenerator(
                opt.batch_size // opt.stride,
                self.cameras_test,
                self.poses_test,
                self.poses_test_2d,
                self.stride,
                pad=self.pad,
                augment=False,
                kps_left=self.kps_left,
                kps_right=self.kps_right,
                joints_left=self.joints_left,
                joints_right=self.joints_right,
                out_all=opt.out_all,
            )
            self.key_index = self.generator.saved_index
            print("INFO: Testing on {} frames".format(self.generator.num_frames()))

    def _subject_resolution(self, subject):
        if subject in ["TS5", "TS6"]:
            return 1920, 1080
        return 2048, 2048

    def _parse_camera_index(self, camera_key):
        if isinstance(camera_key, int):
            return camera_key
        if isinstance(camera_key, str):
            digits = "".join(ch for ch in camera_key if ch.isdigit())
            if digits:
                return int(digits)
        return None

    def _pack_intrinsic(self, subject, camera_value):
        res_w, res_h = self._subject_resolution(subject)

        if isinstance(camera_value, dict):
            if "intrinsic" in camera_value:
                intrinsic = np.asarray(camera_value["intrinsic"], dtype="float32").reshape(-1)
                if intrinsic.size == 9:
                    return intrinsic

            if "K" in camera_value:
                K = np.asarray(camera_value["K"], dtype="float32").reshape(3, 3)
                focal_length = np.array([K[0, 0], K[1, 1]], dtype="float32")
                center = np.array([K[0, 2], K[1, 2]], dtype="float32")
            elif all(k in camera_value for k in ["fx", "fy", "cx", "cy"]):
                focal_length = np.array([camera_value["fx"], camera_value["fy"]], dtype="float32")
                center = np.array([camera_value["cx"], camera_value["cy"]], dtype="float32")
            elif "focal_length" in camera_value and "center" in camera_value:
                focal_length = np.asarray(camera_value["focal_length"], dtype="float32").reshape(2)
                center = np.asarray(camera_value["center"], dtype="float32").reshape(2)
            else:
                return None

            if self.crop_uv == 0:
                center = normalize_screen_coordinates(center, w=res_w, h=res_h).astype("float32")
                focal_length = focal_length / res_w * 2

            radial = np.asarray(camera_value.get("radial_distortion", [0.0, 0.0, 0.0]), dtype="float32").reshape(3)
            tangential = np.asarray(camera_value.get("tangential_distortion", [0.0, 0.0]), dtype="float32").reshape(2)
            return np.concatenate((focal_length, center, radial, tangential)).astype("float32")

        intrinsic = np.asarray(camera_value, dtype="float32").reshape(-1)
        if intrinsic.size != 9:
            return None

        focal_length = intrinsic[:2].copy()
        center = intrinsic[2:4].copy()
        if self.crop_uv == 0 and (np.max(np.abs(center)) > 5 or np.max(np.abs(focal_length)) > 10):
            center = normalize_screen_coordinates(center, w=res_w, h=res_h).astype("float32")
            focal_length = focal_length / res_w * 2
            intrinsic = np.concatenate((focal_length, center, intrinsic[4:]))
        return intrinsic.astype("float32")

    def _register_intrinsics_for_subject(self, camera_map, subject, camera_container, action_name=None):
        if isinstance(camera_container, dict):
            if any(k in camera_container for k in ["intrinsic", "K", "fx", "fy", "focal_length"]):
                intrinsic = self._pack_intrinsic(subject, camera_container)
                if intrinsic is not None:
                    camera_map[(subject, 0)] = intrinsic
                    if action_name is not None:
                        camera_map[(subject, action_name, 0)] = intrinsic
                return

            for cam_key, cam_val in camera_container.items():
                cam_idx = self._parse_camera_index(cam_key)
                if cam_idx is None:
                    continue
                intrinsic = self._pack_intrinsic(subject, cam_val)
                if intrinsic is None:
                    continue
                camera_map[(subject, cam_idx)] = intrinsic
                if action_name is not None:
                    camera_map[(subject, action_name, cam_idx)] = intrinsic
            return

        if isinstance(camera_container, (list, tuple)):
            for cam_idx, cam_val in enumerate(camera_container):
                intrinsic = self._pack_intrinsic(subject, cam_val)
                if intrinsic is None:
                    continue
                camera_map[(subject, cam_idx)] = intrinsic
                if action_name is not None:
                    camera_map[(subject, action_name, cam_idx)] = intrinsic

    def _extract_intrinsics_from_blob(self, blob):
        if blob is None:
            return {}

        if isinstance(blob, np.lib.npyio.NpzFile):
            raw_dict = {k: blob[k] for k in blob.files}
        else:
            raw_dict = blob

        candidates = []
        if isinstance(raw_dict, dict):
            for key in ["intrinsic", "intrinsics", "camera", "cameras", "camera_params"]:
                if key in raw_dict:
                    candidates.append(raw_dict[key])

            if "metadata" in raw_dict:
                metadata = raw_dict["metadata"]
                if isinstance(metadata, np.ndarray) and metadata.shape == ():
                    metadata = metadata.item()
                if isinstance(metadata, dict):
                    for key in ["intrinsic", "intrinsics", "camera", "cameras", "camera_params"]:
                        if key in metadata:
                            candidates.append(metadata[key])

        if isinstance(raw_dict, dict):
            candidates.append(raw_dict)

        camera_map = {}
        for candidate in candidates:
            if isinstance(candidate, np.ndarray) and candidate.shape == ():
                candidate = candidate.item()
            if not isinstance(candidate, dict):
                continue

            for subject, subject_entry in candidate.items():
                if subject not in self.train_list + self.test_list:
                    continue

                if isinstance(subject_entry, dict) and not any(
                    k in subject_entry for k in ["intrinsic", "K", "fx", "fy", "focal_length"]
                ):
                    has_action_level = any(
                        isinstance(x, str) and x.startswith("Seq") for x in subject_entry.keys()
                    )
                    if has_action_level:
                        for action_name, action_entry in subject_entry.items():
                            self._register_intrinsics_for_subject(camera_map, subject, action_entry, action_name=action_name)
                    else:
                        self._register_intrinsics_for_subject(camera_map, subject, subject_entry)
                else:
                    self._register_intrinsics_for_subject(camera_map, subject, subject_entry)

        return camera_map

    def _load_camera_intrinsics(self):
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        candidate_paths = []
        if self.opt.mpi3dhp_intrinsic_path:
            candidate_paths.append(self.opt.mpi3dhp_intrinsic_path)

        candidate_paths.extend(
            [
                os.path.join(project_root, "..", "mpi_inf_3dhp_test_set"),
                os.path.join(project_root, "..", "mpi_inf_3dhp_test_set", "test_util", "camera_calibration"),
                os.path.join(project_root, "mpi_inf_3dhp_test_set"),
                os.path.join(project_root, "mpi_inf_3dhp_test_set", "test_util", "camera_calibration"),
                os.path.join(self.root_path, "data_camera_3dhp.npz"),
                os.path.join(self.root_path, "data_cam_3dhp.npz"),
                os.path.join(self.root_path, "data_intrinsic_3dhp.npz"),
                os.path.join(self.root_path, "data_2d_3dhp.npz"),
            ]
        )

        for path in candidate_paths:
            if not path or not os.path.exists(path):
                continue

            if os.path.isdir(path):
                camera_map = self._parse_official_testset_calib_directory(path)
                if camera_map:
                    print(
                        "INFO: Loaded MPI-INF-3DHP camera intrinsics from {} ({} entries)".format(
                            path, len(camera_map)
                        )
                    )
                    return camera_map
                continue

            lower_path = path.lower()
            blob = None
            if lower_path.endswith(".calib"):
                camera_map = self._parse_official_testset_calib_file(path)
                if camera_map:
                    print(
                        "INFO: Loaded MPI-INF-3DHP camera intrinsics from {} ({} entries)".format(
                            path, len(camera_map)
                        )
                    )
                    return camera_map
                continue
            if lower_path.endswith(".npz") or lower_path.endswith(".npy"):
                blob = np.load(path, allow_pickle=True)
            elif lower_path.endswith(".pkl") or lower_path.endswith(".pickle"):
                with open(path, "rb") as f:
                    blob = pickle.load(f)

            camera_map = self._extract_intrinsics_from_blob(blob)
            if camera_map:
                print(
                    "INFO: Loaded MPI-INF-3DHP camera intrinsics from {} ({} entries)".format(
                        path, len(camera_map)
                    )
                )
                return camera_map

        print(
            "WARN: MPI-INF-3DHP camera intrinsics were not found. "
            "batch_cam will be zeros and TTO will not be effective."
        )
        return None

    def _official_testset_subjects_from_path(self, path):
        lower_name = os.path.basename(path).lower()
        if "ts1-4" in lower_name:
            return ["TS1", "TS2", "TS3", "TS4"]
        if "ts5-6" in lower_name:
            return ["TS5", "TS6"]

        match = re.search(r"ts(\d+)", lower_name)
        if match is None:
            return []
        return ["TS{}".format(int(match.group(1)))]

    def _parse_official_testset_calib_file(self, file_path):
        subjects = self._official_testset_subjects_from_path(file_path)
        if len(subjects) == 0:
            return {}

        camera_entries = []
        current_entry = None
        with open(file_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.split("#", 1)[0].strip()
                if not line:
                    continue

                tokens = line.split()
                keyword = tokens[0]
                if keyword == "camera":
                    if current_entry is not None:
                        camera_entries.append(current_entry)
                    current_entry = {"camera_index": int(tokens[1])}
                    continue

                if current_entry is None:
                    continue

                if keyword == "sensorSize" and len(tokens) >= 3:
                    current_entry["sensor_size"] = [float(tokens[1]), float(tokens[2])]
                elif keyword == "focalLength" and len(tokens) >= 2:
                    current_entry["focal_length_mm"] = float(tokens[1])
                elif keyword == "pixelAspect" and len(tokens) >= 2:
                    current_entry["pixel_aspect"] = float(tokens[1])
                elif keyword == "centerOffset" and len(tokens) >= 3:
                    current_entry["center_offset"] = [float(tokens[1]), float(tokens[2])]
                elif keyword == "distortion" and len(tokens) >= 6:
                    current_entry["distortion"] = [
                        float(tokens[1]),
                        float(tokens[2]),
                        float(tokens[3]),
                        float(tokens[4]),
                        float(tokens[5]),
                    ]

        if current_entry is not None:
            camera_entries.append(current_entry)

        camera_map = {}
        for subject in subjects:
            res_w, res_h = self._subject_resolution(subject)
            for entry in camera_entries:
                if "focal_length_mm" not in entry:
                    continue

                sensor_w, sensor_h = entry.get("sensor_size", [10.0, 10.0])
                center_offset_x, center_offset_y = entry.get("center_offset", [0.0, 0.0])
                pixel_aspect = entry.get("pixel_aspect", 1.0)
                distortion = entry.get("distortion", [0.0, 0.0, 0.0, 0.0, 0.0])

                fx = res_w / sensor_w * entry["focal_length_mm"]
                fy = fx * pixel_aspect
                cx = res_w / 2.0 + res_w * center_offset_x / sensor_w
                cy = res_h / 2.0 + res_h * center_offset_y / sensor_h

                camera_value = {
                    "fx": fx,
                    "fy": fy,
                    "cx": cx,
                    "cy": cy,
                    "radial_distortion": [distortion[0], distortion[1], distortion[4]],
                    "tangential_distortion": [distortion[2], distortion[3]],
                }
                intrinsic = self._pack_intrinsic(subject, camera_value)
                if intrinsic is None:
                    continue
                camera_map[(subject, entry.get("camera_index", 0))] = intrinsic

        return camera_map

    def _parse_official_testset_calib_directory(self, directory_path):
        calib_dir = directory_path
        if os.path.basename(os.path.normpath(calib_dir)).lower() != "camera_calibration":
            nested_calib_dir = os.path.join(calib_dir, "test_util", "camera_calibration")
            if os.path.isdir(nested_calib_dir):
                calib_dir = nested_calib_dir

        if not os.path.isdir(calib_dir):
            return {}

        calib_files = []
        for filename in sorted(os.listdir(calib_dir)):
            if filename.lower().endswith(".calib"):
                calib_files.append(os.path.join(calib_dir, filename))

        camera_map = {}
        for calib_file in calib_files:
            camera_map.update(self._parse_official_testset_calib_file(calib_file))
        return camera_map

    def _lookup_camera_intrinsic(self, subject, action, cam_idx):
        if self.camera_intrinsics is None:
            return None
        key_action = (subject, action, cam_idx)
        if key_action in self.camera_intrinsics:
            return self.camera_intrinsics[key_action]
        key_subject = (subject, cam_idx)
        return self.camera_intrinsics.get(key_subject, None)

    def prepare_data(self, dataset, folder_list):
        for subject in folder_list:
            for action in dataset[subject].keys():
                anim = dataset[subject][action]
                positions_3d = []
                for i in range(len(anim["positions"])):
                    pos_3d = anim["positions"][i]
                    pos_3d[:, 1:] -= pos_3d[:, :1]
                    positions_3d.append(pos_3d)
                anim["positions_3d"] = positions_3d

        keypoints_path = self.root_path + "data_2d_" + self.data_type + ".npz"
        keypoints = np.load(keypoints_path, allow_pickle=True)["positions_2d"].item()

        for subject in folder_list:
            assert (
                subject in keypoints
            ), "Subject {} is missing from the 2D detections dataset".format(subject)
            for action in dataset[subject].keys():
                assert (
                    action in keypoints[subject]
                ), "Action {} of subject {} is missing from the 2D detections dataset".format(
                    action, subject
                )
                for cam_idx in range(len(keypoints[subject][action])):
                    mocap_length = dataset[subject][action]["positions_3d"][cam_idx].shape[0]
                    assert keypoints[subject][action][cam_idx].shape[0] >= mocap_length
                    if keypoints[subject][action][cam_idx].shape[0] > mocap_length:
                        keypoints[subject][action][cam_idx] = keypoints[subject][action][cam_idx][
                            :mocap_length
                        ]

        for subject in folder_list:
            for action in keypoints[subject]:
                for cam_idx, kps in enumerate(keypoints[subject][action]):
                    if subject in ["TS5", "TS6"]:
                        res_w, res_h = 1920, 1080
                    else:
                        res_w, res_h = 2048, 2048

                    if self.crop_uv == 0:
                        kps[..., :2] = normalize_screen_coordinates(kps[..., :2], w=res_w, h=res_h)
                    keypoints[subject][action][cam_idx] = kps

        return keypoints

    def fetch(self, dataset, subjects, subset=1, parse_3d_poses=True):
        out_poses_3d = {}
        out_poses_2d = {}
        out_camera_params = {}
        missing_camera_keys = []

        for subject in subjects:
            for action in self.keypoints[subject].keys():
                if self.action_filter is not None:
                    found = False
                    for a in self.action_filter:
                        if action.startswith(a):
                            found = True
                            break
                    if not found:
                        continue

                poses_2d = self.keypoints[subject][action]
                for i in range(len(poses_2d)):
                    out_poses_2d[(subject, action, i)] = poses_2d[i]

                    intrinsic = self._lookup_camera_intrinsic(subject, action, i)
                    if intrinsic is not None:
                        out_camera_params[(subject, action, i)] = intrinsic
                    elif self.require_camera_params:
                        missing_camera_keys.append((subject, action, i))

                if parse_3d_poses and "positions_3d" in dataset[subject][action]:
                    poses_3d = dataset[subject][action]["positions_3d"]
                    assert len(poses_3d) == len(poses_2d), "Camera count mismatch"
                    for i in range(len(poses_3d)):
                        out_poses_3d[(subject, action, i)] = poses_3d[i]

        if self.require_camera_params and len(missing_camera_keys) > 0:
            raise ValueError(
                "Missing MPI-INF-3DHP camera intrinsics for {} sequence keys, e.g. {}. "
                "Please verify --mpi3dhp_intrinsic_path format or metadata in data_2d_3dhp.npz.".format(
                    len(missing_camera_keys), missing_camera_keys[0]
                )
            )

        if len(out_camera_params) != len(out_poses_2d):
            out_camera_params = None
        if len(out_poses_3d) == 0:
            out_poses_3d = None

        stride = self.downsample
        if subset < 1:
            for key in out_poses_2d.keys():
                n_frames = int(round(len(out_poses_2d[key]) // stride * subset) * stride)
                start = deterministic_random(
                    0, len(out_poses_2d[key]) - n_frames + 1, str(len(out_poses_2d[key]))
                )
                out_poses_2d[key] = out_poses_2d[key][start : start + n_frames : stride]
                if out_poses_3d is not None:
                    out_poses_3d[key] = out_poses_3d[key][start : start + n_frames : stride]
        elif stride > 1:
            for key in out_poses_2d.keys():
                out_poses_2d[key] = out_poses_2d[key][::stride]
                if out_poses_3d is not None:
                    out_poses_3d[key] = out_poses_3d[key][::stride]

        return out_camera_params, out_poses_3d, out_poses_2d

    def __len__(self):
        return len(self.generator.pairs)

    def __getitem__(self, index):
        seq_name, start_3d, end_3d, flip, reverse = self.generator.pairs[index]

        cam, gt_3D, input_2D, action, subject, cam_ind = self.generator.get_batch(
            seq_name, start_3d, end_3d, flip, reverse
        )

        if not self.train and self.test_aug:
            _, _, input_2D_aug, _, _, _ = self.generator.get_batch(
                seq_name, start_3d, end_3d, flip=True, reverse=reverse
            )
            input_2D = np.concatenate(
                (np.expand_dims(input_2D, axis=0), np.expand_dims(input_2D_aug, axis=0)), 0
            )

        bb_box = np.array([0, 0, 1, 1])
        scale = np.float64(1.0)
        return cam, gt_3D, input_2D, action, subject, scale, bb_box, cam_ind
