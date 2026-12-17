"""Estimate body weight from masked RGB images with MobileNetV3-Large."""

from torch import nn


class CSNet(nn.Module):
    """Predict one weight in kg from masked RGB input [B, 3, H, W]."""

    def __init__(self):
        super().__init__()
        from torchvision.models import mobilenet_v3_large

        self.backbone = mobilenet_v3_large(weights=None)
        channels = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Identity()
        self.regressor = nn.Conv2d(channels, 1, kernel_size=1)
        nn.init.normal_(self.regressor.weight, std=0.01)
        nn.init.zeros_(self.regressor.bias)

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError('Input must have shape [batch, 3, height, width]')
        if min(images.shape[-2:]) < 32:
            raise ValueError('Input height and width must both be at least 32 pixels')
        features = self.backbone(images)
        return self.regressor(features[:, :, None, None]).flatten(1)
