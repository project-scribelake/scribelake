"""Visual front-end of Auto-AVSR: a 3D conv "stem" plus a ResNet-18 trunk.

It turns a clip of grey mouth crops into one 512-number vector per video frame.

Shapes in this file:
    input   [batch, time, 1, 88, 88]   time = video frames (25 per second),
                                       1 = grey channel, 88x88 = mouth crop
    output  [batch, time, 512]         one feature vector per frame

Steps:
  1. frontend3D  one 3D convolution that looks at 5 frames x 7x7 pixels at once,
                 so it already sees lip MOVEMENT, not just one still picture.
                 Then BatchNorm, Swish and a max-pool. 88x88 -> 22x22, 64 channels.
  2. trunk       a ResNet-18 (4 stages of 2 residual blocks each) that works on each
                 frame separately as a 2D picture: 22x22 -> 11 -> 6 -> 3, then the
                 average over the 3x3 grid gives 512 numbers per frame.

Weight names match the original checkpoint (prefix "frontend."), e.g.
"frontend3D.0.weight", "trunk.layer2.0.downsample.1.running_mean".
"""

from torch import Tensor, nn


def conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    """3x3 picture convolution with padding 1 (keeps size when stride is 1), no bias."""
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class BasicBlock(nn.Module):
    """One ResNet residual block: two 3x3 convs, and a "shortcut" that skips them.

      conv1 (3x3, maybe stride 2) -> BatchNorm -> Swish
      conv2 (3x3)                 -> BatchNorm
      + shortcut (the input itself, or a 1x1 conv + BatchNorm when the size or
        channel count changes)    -> Swish

    The shortcut lets the block learn only a small "correction" to its input,
    which makes deep networks easy to train. Swish (SiLU) is x * sigmoid(x), a
    smooth version of ReLU; the original uses it everywhere in the front-end.

    Input:  [N, in_channels, H, W]
    Output: [N, out_channels, H / stride, W / stride] (rounded up)
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.SiLU()
        self.conv2 = conv3x3(out_channels, out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.SiLU()
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            # Index 0 = conv, 1 = BatchNorm: same names as the checkpoint.
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x if self.downsample is None else self.downsample(x)
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu2(out + shortcut)


class ResNetTrunk(nn.Module):
    """ResNet-18 body without its first conv (the 3D stem replaces it).

    4 stages, 2 BasicBlocks each. Channels 64 -> 128 -> 256 -> 512; stages 2-4
    halve the picture size. Then average over the remaining picture.

    Input:  [N, 64, 22, 22]   (N = batch * time: each frame is its own picture)
    Output: [N, 512]
    """

    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(BasicBlock(64, 64), BasicBlock(64, 64))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, stride=2), BasicBlock(128, 128))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, stride=2), BasicBlock(256, 256))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, stride=2), BasicBlock(512, 512))
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.avgpool(x).flatten(1)  # [N, 512, 1, 1] -> [N, 512]


class VisualFrontend(nn.Module):
    """3D conv stem + ResNet-18 trunk (the original's Conv3dResNet).

    Input:  [batch, time, 1, 88, 88]  normalised grey mouth crops
    Output: [batch, time, 512]
    The time length is kept: the 3D conv has stride 1 in time and padding 2.
    """

    def __init__(self):
        super().__init__()
        # Index numbers (0 conv, 1 BatchNorm, 2 Swish, 3 max-pool) match the checkpoint.
        self.frontend3D = nn.Sequential(
            # Looks at 5 frames x 7x7 pixels; stride 2 in space halves 88 -> 44.
            nn.Conv3d(1, 64, kernel_size=(5, 7, 7), stride=(1, 2, 2),
                      padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(64),
            nn.SiLU(),
            # Keeps the strongest value in each 3x3 window, stride 2: 44 -> 22.
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )
        self.trunk = ResNetTrunk()

    def forward(self, x: Tensor) -> Tensor:
        batch = x.shape[0]
        x = x.transpose(1, 2)                  # [B, T, 1, H, W] -> [B, 1, T, H, W] (Conv3d layout)
        x = self.frontend3D(x)                 # [B, 64, T, 22, 22]
        time = x.shape[2]
        # Fold time into the batch so the 2D ResNet treats every frame as a picture.
        x = x.transpose(1, 2).reshape(batch * time, x.shape[1], x.shape[3], x.shape[4])
        x = self.trunk(x)                      # [B*T, 512]
        return x.view(batch, time, x.shape[1])  # [B, T, 512]
