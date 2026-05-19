import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa

def get_trainable_variables(model: nn.Module, tag: str = ""):
    """Return named parameters whose name contains `tag`."""
    return [(n, p) for n, p in model.named_parameters() if tag in n]


def get_num_params(params) -> int:
    """Count total scalar parameters across a list of tensors / (name, param) pairs."""
    tensors = [p for _, p in params] if isinstance(params[0], tuple) else params
    return sum(p.numel() for p in tensors)


def leaky_relu(x: torch.Tensor, alpha: float = 0.2) -> torch.Tensor:
    """Leaky ReLU — identical slope used in the original TF implementation."""
    return F.leaky_relu(x, negative_slope=alpha)


def audio_clip(x: torch.Tensor, training: bool) -> torch.Tensor:
    """Pass-through during training; hard-clip to [-1, 1] at inference."""
    if training:
        return x
    return torch.clamp(x, -1.0, 1.0)


def resample(audio: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    return librosa.resample(audio.T, orig_sr=orig_sr, target_sr=new_sr).T


def load(path, sr=22050, mono=True, offset=0.0, duration=None, dtype=np.float32):
    """Load audio; always returns (n_frames, n_channels)."""
    y, orig_sr = librosa.load(path, sr=sr, mono=mono, offset=offset,
                               duration=duration, dtype=dtype)
    if y.ndim == 1:
        y = y[np.newaxis, :]   # add channel dim
    return y.T, orig_sr


def spectrogram_to_audio(magnitude, fft_window, hop_size,
                          phase_iterations=10, phase=None, length=None):
    """
    Reconstruct audio from a magnitude spectrogram.
    Griffin-Lim is used when `phase_iterations > 0`.
    """
    if phase is not None:
        if phase_iterations > 0:
            return _recon_phase(magnitude, fft_window, hop_size,
                                phase_iterations, phase, length)
        stft_matrix = magnitude * np.exp(1j * phase)
        return librosa.istft(stft_matrix, hop_length=hop_size, length=length)
    return _recon_phase(magnitude, fft_window, hop_size, phase_iterations)


def _recon_phase(magnitude, fft_window, hop_size,
                  phase_iterations=10, init_phase=None, length=None):
    """Griffin-Lim phase reconstruction."""
    audio = None
    for i in range(phase_iterations):
        if i == 0:
            if init_phase is None:
                reconstruction = (np.random.random_sample(magnitude.shape)
                                   + 1j * (2 * np.pi * np.random.random_sample(magnitude.shape) - np.pi))
            else:
                reconstruction = np.exp(1j * init_phase)
        else:
            reconstruction = librosa.stft(audio, n_fft=fft_window, hop_length=hop_size)

        spectrum = magnitude * np.exp(1j * np.angle(reconstruction))
        if i == phase_iterations - 1:
            audio = librosa.istft(spectrum, hop_length=hop_size, length=length)
        else:
            audio = librosa.istft(spectrum, hop_length=hop_size)
    return audio


def crop(tensor: torch.Tensor, target_shape: list,
         match_feature_dim: bool = True) -> torch.Tensor:
    """
    Centre-crop a 3-D tensor [B, C, T] along the time (width) axis
    to match `target_shape[1]`. Mirrors the TF implementation exactly.
    """
    shape = list(tensor.shape)            # [B, C, T]
    diff = shape[2] - target_shape[2]
    assert diff >= 0, "Crop target is larger than input"
    if diff == 0:
        return tensor
    # if diff % 2 != 0:
    #     print("WARNING: Cropping with uneven number of extra entries on one side")
    crop_start = diff // 2
    crop_end   = diff - crop_start
    return tensor[:, :, crop_start : shape[2] - crop_end]


def crop_and_concat(x1: torch.Tensor, x2: torch.Tensor,
                    match_feature_dim: bool = True) -> torch.Tensor:
    """
    Crop x1 to x2's time-length, then concatenate along the channel axis.
    Skip-connection operation used in U-Net.
    """
    if x2 is None:
        return x1
    x1 = crop(x1, list(x2.shape), match_feature_dim)
    return torch.cat([x1, x2], dim=1)   # dim=1 is the channel axis


def random_amplify(sample: dict) -> dict:
    """
    Randomly scale each stem with an independent gain in [0.7, 1.0],
    then recompute the mixture as the sum of all stems.
    """
    for key in list(sample.keys()):
        if key != "mix":
            gain = torch.empty(1).uniform_(0.7, 1.0).item()
            sample[key] = gain * sample[key]
    sample["mix"] = sum(v for k, v in sample.items() if k != "mix")
    return sample


def crop_sample(sample: dict, crop_frames: int) -> dict:
    """Remove `crop_frames` frames from both ends of every stem (not mix)."""
    for key, val in list(sample.items()):
        if key != "mix" and crop_frames > 0:
            sample[key] = val[crop_frames:-crop_frames, :]
    return sample


def pad_freqs(tensor, target_shape: list):
    """
    Zero-pad the frequency axis of a spectrogram tensor to `target_shape`.
    Handles both 2-D [F, T] and 4-D [B, F, T, C] inputs.
    """
    if isinstance(tensor, torch.Tensor):
        input_shape = list(tensor.shape)
    else:
        input_shape = list(tensor.shape)

    target_freqs = target_shape[1] if len(target_shape) == 4 else target_shape[0]
    input_freqs  = input_shape[1]   if len(input_shape)  == 4 else input_shape[0]

    diff = target_freqs - input_freqs
    low  = diff // 2
    high = diff - low   # extra bin goes at the end if diff is odd

    if isinstance(tensor, torch.Tensor):
        # F.pad expects padding in reverse dimension order
        if tensor.dim() == 2:            # [F, T]
            return F.pad(tensor, (0, 0, low, high))
        else:                            # [B, F, T, C]
            return F.pad(tensor, (0, 0, 0, 0, low, high, 0, 0))
    else:
        if len(input_shape) == 2:
            return np.pad(tensor, [(low, high), (0, 0)], mode='constant')
        else:
            return np.pad(tensor, [(0, 0), (low, high), (0, 0), (0, 0)], mode='constant')


class LearnedInterpolation(nn.Module):
    """
    Trainable 2× upsampling by learned linear interpolation.
    Between every pair of adjacent feature vectors v1, v2 (of dim F),
    an intermediate vector  w ⊙ v1 + (1−w) ⊙ v2  is inserted,
    where w ∈ [0,1]^F is a learnable weight vector.

    Input/output shape: [B, T, C]  →  [B, 2T−1, C]  (valid) or [B, 2T, C] (same)
    """

    def __init__(self, features: int, padding: str, level: int):
        super().__init__()
        assert padding in ("valid", "same")
        self.padding  = padding
        self.features = features
        # Raw weights; sigmoid constrains them to [0, 1]
        self.weights  = nn.Parameter(torch.randn(features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        w  = torch.sigmoid(self.weights)          # [F]  ∈ [0,1]
        cw = 1.0 - w                              # mirror weights

        # Build a [2, 1, F, F] conv kernel: two FxF diagonal matrices stacked
        diag_w  = torch.diag(w)                   # [F, F]
        diag_cw = torch.diag(cw)                  # [F, F]

        # Reshape to [out_ch, in_ch, kW] for conv1d — applied as a 1×1 conv
        # We treat the two time-neighbours as separate "in-channels" via unfold
        # Original code uses a conv2d with kernel [1, 2]; we replicate that with unfold.
        B, T, C = x.shape
        # Unfold pairs of consecutive frames: [B, T-1, 2C]
        x_t  = x[:, :-1, :]    # left  neighbour
        x_t1 = x[:, 1:,  :]    # right neighbour

        # Intermediate = w⊙x_t + (1-w)⊙x_t1
        intermediate = x_t * w + x_t1 * cw       # [B, T-1, C]

        # Interleave: original, intermediate, original, …
        # Result length: 2T-1 (valid) or 2T (same, pad one extra at end)
        # Allocate output
        num_orig  = T
        num_inter = T - 1
        out_len   = 2 * num_orig - 1 if self.padding == "valid" else 2 * num_orig

        out = torch.zeros(B, out_len, C, device=x.device, dtype=x.dtype)
        out[:, 0::2, :] = x                       # even positions ← originals
        out[:, 1::2, :] = intermediate             # odd  positions ← interpolated
        return out

# Output head helpers

def independent_outputs(featuremap: torch.Tensor, source_names: list,
                        num_channels: int, filter_width: int,
                        padding: str, activation) -> dict:
    """One independent Conv1d head per source — must be called inside a Module."""
    raise RuntimeError(
        "independent_outputs is stateless in TF but needs nn.ModuleDict in PyTorch. "
        "Use UnetAudioSeparator which owns the output heads as submodules."
    )


# Main U-Net model

class UnetAudioSeparator(nn.Module):
    """
    Wave-U-Net: 1-D U-Net for audio source separation.

    Encoder: strided (decimated) 1-D convolutions with LeakyReLU.
    Decoder: learned or bilinear upsampling + skip-connections + 1-D convolutions.
    Output:  per-source Conv1d heads (direct) or difference trick (difference).

    Input tensor shape:  [B, T, C]  (batch, time-samples, channels)
    Output:              dict {source_name: [B, T_out, C]}
    """

    def __init__(self, model_config: dict):
        super().__init__()
        self.num_layers          = model_config["num_layers"]
        self.num_initial_filters = model_config["num_initial_filters"]
        self.filter_size         = model_config["filter_size"]
        self.merge_filter_size   = model_config["merge_filter_size"]
        self.input_filter_size   = model_config["input_filter_size"]
        self.output_filter_size  = model_config["output_filter_size"]
        self.upsampling          = model_config["upsampling"]
        self.output_type         = model_config["output_type"]
        self.context             = model_config["context"]
        self.padding             = "valid" if model_config["context"] else "same"
        self.source_names        = model_config["source_names"]
        self.num_channels        = 1 if model_config["mono_downmix"] else 2
        self.output_activation   = model_config["output_activation"]
        self.normalize           = model_config["normalize"]

        # ── Encoder convolutions ──────────────────────────────────────────
        # First encoder layer uses input_filter_size for the last (deepest) layer
        # and filter_size for all others.  We follow the original loop ordering:
        # the *last* down-conv gets input_filter_size, all others get filter_size.
        self.enc_convs = nn.ModuleList()
        for i in range(self.num_layers):
            in_ch  = self.num_channels if i == 0 else self.num_initial_filters + self.num_initial_filters * (i - 1)
            out_ch = self.num_initial_filters + self.num_initial_filters * i
            # Last encoder conv uses input_filter_size (mirrors TF get_padding logic)
            k = self.input_filter_size if i == self.num_layers - 1 else self.filter_size
            self.enc_convs.append(
                nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=0 if self.padding == "valid" else k // 2)
            )

        # Bottleneck conv (one extra after last decimation)
        bottleneck_in  = self.num_initial_filters + self.num_initial_filters * (self.num_layers - 1)
        bottleneck_out = self.num_initial_filters + self.num_initial_filters * self.num_layers
        self.bottleneck = nn.Conv1d(bottleneck_in, bottleneck_out,
                                    kernel_size=self.filter_size,
                                    padding=0 if self.padding == "valid" else self.filter_size // 2)

        # ── Upsampling modules (learned interpolation) ────────────────────
        if self.upsampling == "learned":
            self.interp_layers = nn.ModuleList([
                LearnedInterpolation(bottleneck_out if i == 0
                                     else self.num_initial_filters + self.num_initial_filters * (self.num_layers - i),
                                     self.padding, i)
                for i in range(self.num_layers)
            ])

        # ── Decoder convolutions ──────────────────────────────────────────
        self.dec_convs = nn.ModuleList()
        for i in range(self.num_layers):
            # Skip-connection doubles the channel count before the merge conv
            enc_ch  = self.num_initial_filters + self.num_initial_filters * (self.num_layers - 1 - i)
            up_ch   = (self.num_initial_filters + self.num_initial_filters * (self.num_layers - i))
            in_ch   = enc_ch + up_ch
            out_ch  = self.num_initial_filters + self.num_initial_filters * (self.num_layers - i - 1)
            self.dec_convs.append(
                nn.Conv1d(in_ch, out_ch, kernel_size=self.merge_filter_size,
                          padding=0 if self.padding == "valid" else self.merge_filter_size // 2)
            )

        # ── Output heads ──────────────────────────────────────────────────
        # After the last decoder conv we concat with the input, so +num_channels
        final_ch = self.num_initial_filters + self.num_channels
        if self.output_type == "direct":
            # Independent head for every source
            self.output_heads = nn.ModuleDict({
                name: nn.Conv1d(final_ch, self.num_channels,
                                kernel_size=self.output_filter_size,
                                padding=0 if self.padding == "valid" else self.output_filter_size // 2)
                for name in self.source_names
            })
        elif self.output_type == "difference":
            # One head per source except the last (computed by subtraction)
            self.output_heads = nn.ModuleDict({
                name: nn.Conv1d(final_ch, self.num_channels,
                                kernel_size=self.output_filter_size,
                                padding=0 if self.padding == "valid" else self.output_filter_size // 2)
                for name in self.source_names[:-1]
            })
        else:
            raise NotImplementedError(f"output_type '{self.output_type}' not supported")

    # ── Padding calculation (ported 1-to-1 from TF) ──────────────────────

    def get_padding(self, shape: list):
        """
        Calculate required input / output shapes so the U-Net produces the
        desired `shape` as its output (context / valid-padding mode only).
        """
        if self.context:
            rem = float(shape[1])
            rem -= self.output_filter_size - 1        # output conv
            for _ in range(self.num_layers):
                rem += self.merge_filter_size - 1
                rem = (rem + 1.0) / 2.0
            x = int(np.ceil(rem))
            assert x >= 2

            output_shape = x
            input_shape  = x + self.filter_size - 1  # bottleneck conv

            for i in range(self.num_layers):
                output_shape = 2 * output_shape - 1 - (self.merge_filter_size - 1)
                input_shape  = 2 * input_shape  - 1
                if i < self.num_layers - 1:
                    input_shape += self.filter_size - 1
                else:
                    input_shape += self.input_filter_size - 1

            output_shape -= self.output_filter_size - 1

            input_shape  = [shape[0], input_shape,  self.num_channels]
            output_shape = [shape[0], output_shape, self.num_channels]
            return input_shape, output_shape
        else:
            return ([shape[0], shape[1], self.num_channels],
                    [shape[0], shape[1], self.num_channels])

    # ── Forward pass ─────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor, training: bool = True) -> dict:
        """
        x: [B, T, C]  — mixture waveform
        Returns dict {source_name: [B, T_out, C]}
        """
        # Conv1d expects [B, C, T]; we'll permute on the way in/out
        # to keep the rest of the code in [B, T, C] to match original closely.
        if self.normalize:
            mono = x.mean(dim=1, keepdim=True)
            mean = mono.mean(dim=-1, keepdim=True)
            std = mono.std(dim=-1, keepdim=True)
        else:
            mean = 0
            std = 1
        x = (x - mean) / (1e-5 + std)
        enc_outputs = []
        current = x   # [B, T, C]

        # ── Encoder ──────────────────────────────────────────────────────
        for i, conv in enumerate(self.enc_convs):
            current = leaky_relu(conv(current))
            enc_outputs.append(current)
            current = current[:, :, ::2]   # decimate by 2 along time

        # Bottleneck
        current = leaky_relu(self.bottleneck(current))

        # ── Decoder ──────────────────────────────────────────────────────
        for i, conv in enumerate(self.dec_convs):
            # Upsample
            if self.upsampling == "learned":
                current = self.interp_layers[i](current)
            else:
                # Bilinear (nearest-neighbour equivalent in 1-D via interpolate)
                target_len = (current.shape[1] * 2 - 1 if self.context
                              else current.shape[1] * 2)
                # [B, T, C] → [B, C, T] → interpolate → [B, C, T'] → [B, T', C]
                current = F.interpolate(current,
                                        size=target_len,
                                        mode="linear",
                                        align_corners=True if self.context else False
                                        )

            # Skip connection (crop enc to dec's time-length, then concat)
            skip    = enc_outputs[-(i + 1)]
            current = crop_and_concat(skip, current, match_feature_dim=False)

            # Merge conv
            current = leaky_relu(conv(current))

        # Final skip with the raw input
        current = crop_and_concat(x, current, match_feature_dim=False)

        # ── Output activation ─────────────────────────────────────────────
        if self.output_activation == "tanh":
            out_act = torch.tanh
        elif self.output_activation == "linear":
            out_act = lambda t: audio_clip(t, training)
        else:
            raise NotImplementedError

        # ── Output heads ─────────────────────────────────────────────────
        # current: [B, T, C]
        inp = current   # [B, C, T] for Conv1d

        if self.output_type == "direct":
            return {
                name: out_act(head(inp)) * std + mean
                for name, head in self.output_heads.items()
            }

        elif self.output_type == "difference":
            outputs   = {}
            sum_source = 0

            for name, head in self.output_heads.items():
                out = out_act(head(inp))
                outputs[name] = out
                sum_source = sum_source + out

            cropped_input = crop(x, list(sum_source.shape), match_feature_dim=False)
            last = audio_clip(cropped_input - sum_source, training)

            outputs[self.source_names[-1]] = last

            # 🔥 DENORMALIZE Ở ĐÂY
            outputs = {
                k: v * std + mean
                for k, v in outputs.items()
            }

            return outputs