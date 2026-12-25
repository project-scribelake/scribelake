"""PANNs CNN14, rebuilt by us layer by layer (Kong et al., 2020).

Two versions share the same body ("trunk") and the same weight names:

  Cnn14                   one set of 527 AudioSet scores for the whole clip
                          (checkpoint "Cnn14_mAP=0.431.pth").
  Cnn14DecisionLevelMax   527 scores for every 10 ms frame, so we can see
                          when music starts and stops
                          (checkpoint "Cnn14_DecisionLevelMax_mAP=0.385.pth").

The path through the trunk, with shapes for 10 s of 32 kHz audio (320,000 samples):

  audio                          [B, 320000]
  frontend (log-mel)             [B, 1, 1001, 64]   1001 frames of 10 ms, 64 mel bins
  bn0 over the 64 mel bins       [B, 1, 1001, 64]
  SpecAugment (training only)    [B, 1, 1001, 64]
  conv_block1 + avg pool 2x2     [B,   64, 500, 32]
  conv_block2 + avg pool 2x2     [B,  128, 250, 16]
  conv_block3 + avg pool 2x2     [B,  256, 125,  8]
  conv_block4 + avg pool 2x2     [B,  512,  62,  4]
  conv_block5 + avg pool 2x2     [B, 1024,  31,  2]
  conv_block6 (pool 1x1 = none)  [B, 2048,  31,  2]
  mean over the mel axis         [B, 2048,  31]     31 time steps of 320 ms each

(Dropout 0.2 after every conv block, only while training.)
The two versions differ only in the head that turns this into scores.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .blocks import ConvBlock, SpecAugmentation, init_bn, init_layer
from .mel import N_MELS, LogMelFilterBank, Spectrogram

N_CLASSES = 527  # AudioSet sound labels ("Music" is index 137, "Speech" is 0)
CHANNELS = (64, 128, 256, 512, 1024, 2048)
DOWNSAMPLE = 32  # time is halved 5 times: 2**5 = 32 input frames per output step


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Number of weights in the model (all, or only those that training changes)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


class _Cnn14Trunk(nn.Module):
    """Everything shared by both CNN14 versions: frontend + bn0 + 6 conv blocks.

    The attribute names below are exactly the names in the PANNs checkpoints
    (spectrogram_extractor, logmel_extractor, bn0, conv_block1..6, fc1,
    fc_audioset), which is what lets load_state_dict(strict=True) work.
    """

    def __init__(self, n_classes: int = N_CLASSES):
        super().__init__()
        # Frontend (from mel.py): audio -> power spectrogram -> log-mel. Frozen.
        self.spectrogram_extractor = Spectrogram()
        self.logmel_extractor = LogMelFilterBank()
        # Training-only random masking; no weights, so no state-dict keys.
        self.spec_augmenter = SpecAugmentation(time_drop_width=64, time_stripes_num=2,
                                               freq_drop_width=8, freq_stripes_num=2)
        # One BatchNorm "channel" per mel bin: each frequency band gets its own
        # learned scale and shift, so loud low bands and quiet high bands end up
        # on a similar range.
        self.bn0 = nn.BatchNorm2d(N_MELS)

        self.conv_block1 = ConvBlock(1, CHANNELS[0])
        self.conv_block2 = ConvBlock(CHANNELS[0], CHANNELS[1])
        self.conv_block3 = ConvBlock(CHANNELS[1], CHANNELS[2])
        self.conv_block4 = ConvBlock(CHANNELS[2], CHANNELS[3])
        self.conv_block5 = ConvBlock(CHANNELS[3], CHANNELS[4])
        self.conv_block6 = ConvBlock(CHANNELS[4], CHANNELS[5])

        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, n_classes, bias=True)
        self.init_weight()

    def init_weight(self) -> None:
        init_bn(self.bn0)
        init_layer(self.fc1)
        init_layer(self.fc_audioset)

    def log_mel(self, audio: Tensor) -> Tensor:
        """[B, samples] at 32 kHz -> log-mel picture [B, 1, frames, 64]."""
        return self.logmel_extractor(self.spectrogram_extractor(audio))

    def features(self, audio: Tensor) -> tuple[Tensor, int]:
        """Run the shared trunk.

        Returns (x, frames): x is [B, 2048, frames // 32] (one 2048-number
        vector per 320 ms step), frames is the number of log-mel frames.
        """
        x = self.log_mel(audio)  # [B, 1, T, 64]
        frames = x.shape[2]

        # BatchNorm2d normalises dim 1. Swap dims 1 and 3 so the 64 mel bins sit
        # in dim 1, normalise, then swap back: [B,1,T,64] -> [B,64,T,1] -> back.
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)

        if self.training:
            x = self.spec_augmenter(x)

        blocks = [self.conv_block1, self.conv_block2, self.conv_block3,
                  self.conv_block4, self.conv_block5, self.conv_block6]
        for i, block in enumerate(blocks):
            pool = (1, 1) if i == len(blocks) - 1 else (2, 2)
            x = block(x, pool_size=pool, pool_type="avg")
            x = F.dropout(x, p=0.2, training=self.training)

        x = torch.mean(x, dim=3)  # average away the mel axis -> [B, 2048, T']
        return x, frames


class Cnn14(_Cnn14Trunk):
    """CNN14 clip tagger: one probability per AudioSet label for the whole clip.

    Head, after the trunk's [B, 2048, T']:
      max over time + mean over time   [B, 2048]   "loudest moment" + "overall level"
      dropout 0.5, fc1 + ReLU          [B, 2048]   -> this is the embedding
      fc_audioset + sigmoid            [B, 527]    independent yes/no per label

    forward(audio [B, samples]) returns
      {"clipwise_output": [B, 527] in 0..1, "embedding": [B, 2048]}.
    """

    def forward(self, audio: Tensor) -> dict:
        x, _ = self.features(audio)
        x = torch.max(x, dim=2).values + torch.mean(x, dim=2)
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu_(self.fc1(x))
        embedding = F.dropout(x, p=0.5, training=self.training)
        # As in the original: the scores use x (before that last dropout).
        clipwise_output = torch.sigmoid(self.fc_audioset(x))
        return {"clipwise_output": clipwise_output, "embedding": embedding}


def interpolate(x: Tensor, ratio: int) -> Tensor:
    """Stretch frame scores back in time by repeating each step `ratio` times.

    [B, T', C] -> [B, T' * ratio, C]. The trunk shrank time 32x, so every
    320 ms score is copied to the 32 log-mel frames (10 ms each) it covers.
    """
    b, t, c = x.shape
    return x[:, :, None, :].repeat(1, 1, ratio, 1).reshape(b, t * ratio, c)


def pad_framewise_output(x: Tensor, frames: int) -> Tensor:
    """Pad [B, T, C] up to [B, frames, C] by repeating the last frame.

    Pooling drops leftover frames (e.g. 1001 -> 31 steps -> 992 frames), so a
    few frames at the end are missing; they copy the final score.
    """
    pad = x[:, -1:, :].repeat(1, frames - x.shape[1], 1)
    return torch.cat((x, pad), dim=1)


class Cnn14DecisionLevelMax(_Cnn14Trunk):
    """CNN14 frame tagger ("sound event detection"): scores for every 10 ms.

    Head, after the trunk's [B, 2048, T']:
      smooth over 3 neighbouring steps (max pool + avg pool, stride 1)  [B, 2048, T']
      dropout 0.5, per step: fc1 + ReLU, dropout 0.5                     [B, T', 2048]
      per step: fc_audioset + sigmoid  ("segmentwise", 320 ms each)      [B, T', 527]
      clip score = max over steps (the label is present if it is
                   present anywhere in the clip)                          [B, 527]
      repeat each step 32x and pad to the log-mel length                 [B, frames, 527]

    forward(audio [B, samples]) returns
      {"framewise_output": [B, frames, 527], "clipwise_output": [B, 527],
       "embedding": [B, 2048]}
    frames = samples // 320 + 1 (101 for 1 s, 1001 for 10 s).
    "embedding" is our addition (the original returns only the two outputs):
    the per-step fc1 vectors, max over time, so this model also gives one
    2048-number summary per clip.
    """

    def __init__(self, n_classes: int = N_CLASSES):
        super().__init__(n_classes)
        self.interpolate_ratio = DOWNSAMPLE

    def forward(self, audio: Tensor) -> dict:
        x, frames = self.features(audio)
        # Each step also sees its two neighbours. avg_pool1d counts the zero
        # padding at the edges (PyTorch default), exactly as the original.
        x = F.max_pool1d(x, kernel_size=3, stride=1, padding=1) + \
            F.avg_pool1d(x, kernel_size=3, stride=1, padding=1)
        x = F.dropout(x, p=0.5, training=self.training)
        x = x.transpose(1, 2)  # [B, T', 2048]: Linear works on the last dim
        x = F.relu_(self.fc1(x))
        x = F.dropout(x, p=0.5, training=self.training)
        embedding = torch.max(x, dim=1).values
        segmentwise_output = torch.sigmoid(self.fc_audioset(x))
        clipwise_output = torch.max(segmentwise_output, dim=1).values

        framewise_output = interpolate(segmentwise_output, self.interpolate_ratio)
        framewise_output = pad_framewise_output(framewise_output, frames)
        return {"framewise_output": framewise_output,
                "clipwise_output": clipwise_output,
                "embedding": embedding}
