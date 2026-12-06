"""Original DriverGaze360-Net (Video Swin-S + 3D decoder) for evaluating the author's checkpoint.

Architecture copied from the author's released code (see
results/ablation_v2_audit/author_drivergaze360_net.py); only the saliency head is
executed at inference, but the semantic-segmentation head is kept so the
published checkpoint loads with strict=True.
"""
from collections import OrderedDict

import torch
import torch.nn as nn
from torchvision.models import swin_transformer, video


class VideoSwinBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = video.swin3d_s(weights=None)  # weights come from the checkpoint
        self.patch_embed = backbone.patch_embed
        self.pos_drop = backbone.pos_drop
        self.layers = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for layer in backbone.features:
            if isinstance(layer, swin_transformer.PatchMerging):
                self.downsamples.append(layer)
            else:
                self.layers.append(layer)
        self.downsamples.append(None)

    def forward(self, x):  # x: B C T H W
        x = self.pos_drop(self.patch_embed(x))
        out = []
        for layer, downsample in zip(self.layers, self.downsamples):
            x = layer(x.contiguous()).contiguous()
            out.append(x.permute(0, 4, 1, 2, 3))
            if downsample:
                x = downsample(x)
        return out[::-1]


class DecoderSwin(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        up = nn.Upsample(scale_factor=(1, 2, 2), mode="trilinear", align_corners=False)
        self.upsampling = up
        self.convtsp1 = nn.Sequential(
            nn.Conv3d(768, 384, (1, 3, 3), 1, (0, 1, 1), bias=False), nn.ReLU(), up)
        self.convtsp2 = nn.Sequential(
            nn.Conv3d(384, 192, (3, 3, 3), (3, 1, 1), (0, 1, 1), bias=False), nn.ReLU(), up)
        self.convtsp3 = nn.Sequential(
            nn.Conv3d(192, 96, (5, 3, 3), (5, 1, 1), (0, 1, 1), bias=False), nn.ReLU(), up)
        self.num_classes = num_classes
        self.sal_head = self._head(1, nn.Sigmoid)
        self.ss_head = self._head(num_classes, nn.Identity)

    def _head(self, out_channels, activation):
        return nn.Sequential(OrderedDict([
            ("conv3_1", nn.Conv3d(96, 64, (5, 3, 3), (5, 1, 1), (0, 1, 1), bias=False)),
            ("relu_1", nn.ReLU()),
            ("up_1", self.upsampling),
            ("conv3_2", nn.Conv3d(64, 32, (1, 3, 3), (2, 1, 1), (0, 1, 1), bias=False)),
            ("relu_2", nn.ReLU()),
            ("up_2", self.upsampling),
            ("conv3_3", nn.Conv3d(32, out_channels, (1, 1, 1), (1, 1, 1), bias=True)),
            ("acc", activation()),
        ]))

    def forward_saliency(self, y):
        z = self.convtsp1(y[0])
        z = torch.cat((z, y[1]), 2)
        z = self.convtsp2(z)
        z = torch.cat((z, y[2]), 2)
        z = self.convtsp3(z)
        z = torch.cat((z, y[3]), 2)
        z = self.sal_head(z)
        return z.view(z.size(0), 1, z.size(3), z.size(4))


class AuthorDriverGaze360(nn.Module):
    """Input [B, 16, 3, 224, 1120] -> sigmoid saliency [B, 1, 224, 1120]."""

    def __init__(self):
        super().__init__()
        self.backbone = VideoSwinBackbone()
        self.decoder = DecoderSwin()

    def forward(self, rgb):
        return self.decoder.forward_saliency(self.backbone(rgb.permute(0, 2, 1, 3, 4)))


def load_author_checkpoint(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    model = AuthorDriverGaze360()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
