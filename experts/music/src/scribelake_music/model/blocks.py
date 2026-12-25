"""Building blocks of PANNs CNN14: weight set-up, the conv block, and SpecAugment.

Shapes in this file use the image-style layout that CNN14 works with:
    [batch, channels, time_frames, mel_bins]
The log-mel spectrogram is treated like a one-channel picture: time goes down
the rows and frequency (mel bins) goes across the columns.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def init_layer(layer: nn.Module) -> None:
    """Give a Linear or Conv layer sensible starting weights (Xavier uniform).

    Xavier picks random weights whose size depends on how many inputs and
    outputs the layer has, so signals neither blow up nor fade out as they pass
    through many layers. Any bias starts at 0. Same as the original PANNs code.
    (Only matters when training from scratch; loading weights overwrites it.)
    """
    nn.init.xavier_uniform_(layer.weight)
    if getattr(layer, "bias", None) is not None:
        layer.bias.data.fill_(0.0)


def init_bn(bn: nn.Module) -> None:
    """Start a BatchNorm layer as "do nothing": scale 1, shift 0."""
    bn.bias.data.fill_(0.0)
    bn.weight.data.fill_(1.0)


POOL_TYPES = ("avg", "max", "avg+max")


class ConvBlock(nn.Module):
    """Two 3x3 convolutions (each followed by BatchNorm and ReLU), then pooling.

    What each step does:
      conv 3x3   looks at a small 3x3 patch of the picture (3 frames x 3 mel bins)
                 and learns local patterns such as a note onset or a harmonic.
                 No bias, because the BatchNorm right after adds its own shift.
      BatchNorm  rescales each channel to a steady range so training is stable.
      ReLU       keeps positive values and sets negatives to 0 (the non-linearity).
      pooling    shrinks the picture, e.g. 2x2 halves both time and frequency,
                 so later blocks see a wider area for the same cost.
                 "avg" = average of each window, "max" = largest value,
                 "avg+max" = the two added together.

    Input:  [batch, in_channels,  time, mel]
    Output: [batch, out_channels, time // pool_t, mel // pool_f]
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3),
                               stride=(1, 1), padding=(1, 1), bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3),
                               stride=(1, 1), padding=(1, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.init_weight()

    def init_weight(self) -> None:
        init_layer(self.conv1)
        init_layer(self.conv2)
        init_bn(self.bn1)
        init_bn(self.bn2)

    def forward(self, x: Tensor, pool_size=(2, 2), pool_type: str = "avg") -> Tensor:
        # padding=1 keeps the size the same through each 3x3 conv.
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_type == "avg":
            return F.avg_pool2d(x, kernel_size=pool_size)
        if pool_type == "max":
            return F.max_pool2d(x, kernel_size=pool_size)
        if pool_type == "avg+max":
            return F.avg_pool2d(x, kernel_size=pool_size) + F.max_pool2d(x, kernel_size=pool_size)
        raise ValueError(f"pool_type must be one of {POOL_TYPES}, got {pool_type!r}")


class DropStripes(nn.Module):
    """Blank out a few random stripes (set them to 0) along one axis.

    Used only while training, so the model cannot rely on one exact moment or
    one exact frequency band, and becomes more robust. Each example in the batch
    gets its own random stripes: `stripes_num` stripes, each 0 to
    `drop_width - 1` wide, at a random start position.

    dim=2 drops stripes of time frames, dim=3 drops stripes of mel bins.
    Input and output: [batch, channels, time, mel] (same shape).
    It has no learned weights, so it adds nothing to the state dict.
    Same rule as torchlibrosa's DropStripes used by the original PANNs.
    """

    def __init__(self, dim: int, drop_width: int, stripes_num: int):
        super().__init__()
        assert dim in (2, 3), "dim 2 = time, dim 3 = frequency"
        self.dim = dim
        self.drop_width = drop_width
        self.stripes_num = stripes_num

    def forward(self, x: Tensor) -> Tensor:
        if not self.training:
            return x
        x = x.clone()  # do not change the caller's tensor
        total = x.shape[self.dim]
        for b in range(x.shape[0]):
            for _ in range(self.stripes_num):
                width = int(torch.randint(0, self.drop_width, (1,)))
                start = int(torch.randint(0, max(total - width, 1), (1,)))
                if self.dim == 2:
                    x[b, :, start:start + width, :] = 0
                else:
                    x[b, :, :, start:start + width] = 0
        return x


class SpecAugmentation(nn.Module):
    """SpecAugment: drop random time stripes, then random frequency stripes.

    PANNs settings: 2 time stripes up to 64 frames wide (about 0.64 s), and
    2 frequency stripes up to 8 mel bins wide. Training only; in eval mode the
    input passes through unchanged. No learned weights.
    Input and output: [batch, 1, time, mel].
    """

    def __init__(self, time_drop_width: int = 64, time_stripes_num: int = 2,
                 freq_drop_width: int = 8, freq_stripes_num: int = 2):
        super().__init__()
        self.time_dropper = DropStripes(dim=2, drop_width=time_drop_width, stripes_num=time_stripes_num)
        self.freq_dropper = DropStripes(dim=3, drop_width=freq_drop_width, stripes_num=freq_stripes_num)

    def forward(self, x: Tensor) -> Tensor:
        return self.freq_dropper(self.time_dropper(x))
