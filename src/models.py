"""The small CNN used by every run: centralised, client-only and federated."""

import torch.nn as nn


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        # GroupNorm, not BatchNorm: BatchNorm keeps running averages of each client's
        # data, and averaging those across uneven clients harms the global model.
        nn.GroupNorm(8, c_out),
        nn.ReLU(),
    )


class SmallCNN(nn.Module):
    """Input 3x128x128 -> feature maps 256x16x16 -> average pool -> linear layer."""

    def __init__(self, n_classes=10, width=32):
        super().__init__()
        self.stem = nn.Sequential(
            conv_block(3, width), nn.MaxPool2d(2),              # 128 -> 64
            conv_block(width, width * 2), nn.MaxPool2d(2),      # 64 -> 32
            conv_block(width * 2, width * 4), nn.MaxPool2d(2),  # 32 -> 16
        )
        # No pooling after this block, so Grad-CAM gets a 16x16 grid rather than 8x8.
        self.last_conv = conv_block(width * 4, width * 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(width * 8, n_classes)

    def forward(self, x):
        x = self.last_conv(self.stem(x))
        return self.head(self.pool(x).flatten(1))
