import torch
import torch.nn as nn
import warnings
import random

warnings.filterwarnings("ignore")

class Shift(nn.Module):
    """Tăng cường dữ liệu bằng cách dịch chuyển thời gian."""

    def __init__(self, shift: int = 3, same: bool = False):
        super().__init__()
        self.shift = shift
        self.same = same

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        batch, sources, channels, time = wav.size()
        length = time - self.shift

        if self.shift <= 0:
            return wav

        if not self.training:
            return wav[..., :length]

        srcs = 1 if self.same else sources
        offsets = torch.randint(
            low=0, high=self.shift, size=(batch, srcs, 1, 1), device=wav.device
        )
        offsets = offsets.expand(-1, sources, channels, -1)
        indexes = torch.arange(length, device=wav.device).view(1, 1, 1, length)
        return wav.gather(3, indexes + offsets)


class FlipChannel(nn.Module):
    """Tăng cường dữ liệu bằng cách đảo kênh âm thanh stereo."""

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        batch, sources, channels, time = wav.size()

        if self.training and channels == 2:
            flip_mask = torch.randint(
                2, (batch, sources, 1, 1), device=wav.device, dtype=torch.float32
            )
            flip_mask = flip_mask.expand(-1, -1, -1, time)
            wav = wav * flip_mask + wav.flip(2) * (1 - flip_mask)

        return wav


class FlipSign(nn.Module):
    """Tăng cường dữ liệu bằng cách đảo dấu (phase inversion)."""

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if self.training:
            batch, sources, channels, time = wav.size()
            signs = torch.randint(
                2, (batch, sources, 1, 1), device=wav.device, dtype=torch.float32
            )
            signs = signs * 2 - 1
            wav = wav * signs

        return wav


class Scale(nn.Module):
    """Tăng cường dữ liệu bằng cách thay đổi biên độ."""

    def __init__(self, proba: float = 1.0, min_val: float = 0.25, max_val: float = 1.25):
        super().__init__()
        self.proba = proba
        self.min = min_val
        self.max = max_val

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if self.training and random.random() < self.proba:
            batch, sources, _, _ = wav.size()
            scale = torch.empty((batch, sources, 1, 1), device=wav.device).uniform_(
                self.min, self.max
            )
            wav = wav * scale

        return wav


class Remix(nn.Module):
    """Module trộn (remix) các nguồn trong batch để tạo hỗn hợp mới."""

    def __init__(self, group_size=4):
        super().__init__()
        self.group_size = group_size

    def forward(self, wav):
        batch, streams, channels, time = wav.size()
        device = wav.device

        if self.training:
            group_size = self.group_size
            if batch % group_size != 0:
                return wav
            groups = batch // group_size
            wav = wav.view(groups, group_size, streams, channels, time)

            permutations = torch.argsort(
                torch.rand(groups, group_size, streams, 1, 1, device=device), dim=1
            )

            wav = wav.gather(1, permutations.expand(-1, -1, -1, channels, time))
            wav = wav.view(batch, streams, channels, time)

        return wav


class DataAugment(nn.Module):
    """Pipeline tăng cường dữ liệu audio hoàn chỉnh."""

    def __init__(
        self,
        shift: int = 3,
        min_val: float = 0.25,
        max_val: float = 1.25,
        proba: float = 1.0,
        same: bool = False,
    ):
        super().__init__()
        self.shift = Shift(shift, same)
        self.scale = Scale(proba, min_val, max_val)
        self.flip_channel = FlipChannel()
        self.flip_sign = FlipSign()

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = self.shift(wav)
        x = self.scale(x)
        x = self.flip_channel(x)
        x = self.flip_sign(x)
        return x
