"""Single-frame, 17-joint part-sharing variant of model_Gaussian.

Only the spatial branch changes. Global GCN, channel mixing and output heads
retain the baseline architecture. No extra labels or test-time weight updates.
"""
from functools import partial

import torch
from torch import nn

from model.model_Gaussian import Block, Model as GaussianModel, Mlp


class PartSpatialMixer(nn.Module):
    # Same order as graph_frames.Graph('hm36_gt'): proximal -> distal.
    PARTS = ((11, 12, 13), (14, 15, 16), (4, 5, 6), (1, 2, 3),
             (0, 7, 8, 9, 10))

    def __init__(self, share=True, drop=0.05):
        super().__init__()
        self.share = share
        self.part_keys = ('arm', 'arm', 'leg', 'leg', 'torso') if share else (
            'left_arm', 'right_arm', 'left_leg', 'right_leg', 'torso')
        self.mixers = nn.ModuleDict()
        for key, joints in zip(self.part_keys, self.PARTS):
            if key not in self.mixers:
                self.mixers[key] = Mlp(len(joints), 2 * len(joints),
                                       len(joints), drop=drop)
        # Concatenated part order is NOT the dataset's joint order.
        order = torch.tensor([j for part in self.PARTS for j in part])
        self.register_buffer('part_order', order, persistent=False)
        self.register_buffer('joint_order', torch.argsort(order), persistent=False)

    def forward(self, x):
        # [B,17,C] -> ordered local groups -> [B,17,C]. All indexing is differentiable.
        if x.ndim != 3 or x.shape[1] != 17:
            raise ValueError('PartSpatialMixer expects [B,17,C]')
        groups = x.index_select(1, self.part_order).split((3, 3, 3, 3, 5), dim=1)
        updates = [self.mixers[key](part.transpose(1, 2)).transpose(1, 2)
                   for key, part in zip(self.part_keys, groups)]
        return torch.cat(updates, dim=1).index_select(1, self.joint_order)


class PartBlock(Block):
    def __init__(self, *args, share=True, **kwargs):
        super().__init__(*args, **kwargs)
        # Normalize channels independently per joint in the local branch.
        self.norm3 = nn.LayerNorm(self.norm2.normalized_shape, eps=self.norm2.eps)
        self.spatial_mlp = PartSpatialMixer(share=share)

    def forward(self, x):
        global_features = self.norm1(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.drop_path(self.gcn1(global_features))
        return x + self.drop_path(
            self.channel_mlp(self.norm2(x)) + self.spatial_mlp(self.norm3(x)))


class Model(GaussianModel):
    def __init__(self, args):
        if args.n_joints != 17 or getattr(args, 'out_joints', 17) != 17:
            raise ValueError('model_PartGaussian requires the H36M-order 17-joint layout')
        if args.channel != 512:
            raise ValueError('The retained baseline encoder requires --channel 512')
        if getattr(args, 'frames', 1) != 1:
            raise ValueError('model_PartGaussian currently supports --frames 1 only')
        if args.layers < 1:
            raise ValueError('--layers must be positive')
        super().__init__(args)
        rates = torch.linspace(0, 0.2, args.layers).tolist()
        self.GCN_MLP.blocks = nn.ModuleList([
            PartBlock(17, args.channel, args.token_dim, args.d_hid, self.A,
                      drop_path=rate, norm_layer=partial(nn.LayerNorm, eps=1e-6),
                      share=getattr(args, 'part_share', True))
            for rate in rates
        ])

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, 17, 2):
            raise ValueError('model_PartGaussian expects [B,1,17,2]')
        return super().forward(x)
