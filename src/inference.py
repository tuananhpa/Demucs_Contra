"""
inference.py — Music Source Separation: evaluation & inference utilities
=========================================================================
Metrics implemented in pure PyTorch (fully vectorized, no external BSS lib):
  • SDR   – Signal-to-Distortion Ratio          (BSS Eval v3, sample-level)
  • SI-SDR – Scale-Invariant SDR                (zero-mean, Le Roux et al.)
  • SIR   – Signal-to-Interference Ratio        (BSS Eval v3, sample-level)
  • SAR   – Signal-to-Artifacts Ratio           (BSS Eval v3, sample-level)
  • L1    – Mean Absolute Error

All metric functions:
  - Work entirely on GPU tensors (no .cpu() / numpy inside loops)
  - Are fully vectorized over (batch, sources, channels) — zero Python loops
    in the hot path
  - Handle silent sources / zero-energy estimates gracefully (no ±inf)
"""

import os
import glob

import numpy as np
import torch
import torch.nn.functional as F
import soundfile as sf
import librosa
from tqdm import tqdm
import matplotlib.pyplot as plt
import json
import config

from modeling.train import center_trim, stack_estimate


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers (vectorized)
# ─────────────────────────────────────────────────────────────────────────────

def _project(signal: torch.Tensor, basis: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Project `signal` onto `basis` (last dimension is time).

    Args:
        signal: (..., T)
        basis:  (..., T)  — same shape
    Returns:
        projection: (..., T)
    """
    dot      = (signal * basis).sum(dim=-1, keepdim=True)          # (..., 1)
    norm_sq  = (basis * basis).sum(dim=-1, keepdim=True) + eps     # (..., 1)
    return (dot / norm_sq) * basis                                  # (..., T)


# ─────────────────────────────────────────────────────────────────────────────
# Public metric functions
# All accept:
#   reference : torch.Tensor  (n_sources, n_channels, T)   — ground truth
#   estimate  : torch.Tensor  (n_sources, n_channels, T)   — model output
# All return:
#   torch.Tensor  (n_sources,)   — one scalar per source (mean over channels)
# ─────────────────────────────────────────────────────────────────────────────

def compute_sdr(
    reference: torch.Tensor,
    estimate: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    SDR — Signal-to-Distortion Ratio (BSS Eval v3, sample-level, no filter).

        s_target = proj(estimate_i → reference_i)
        e_noise  = estimate_i − s_target
        SDR_i    = 10·log10(‖s_target‖² / ‖e_noise‖²)

    Fully vectorized over sources × channels.
    Silent sources / zero estimates → returns 0.0 dB (masked out).
    """
    # (n_sources, n_channels, T)
    s_target = _project(estimate, reference, eps)           # (S, C, T)
    e_noise  = estimate - s_target                          # (S, C, T)

    num = (s_target ** 2).sum(dim=-1)                       # (S, C)
    den = (e_noise  ** 2).sum(dim=-1) + eps                 # (S, C)

    sdr_per_ch = 10.0 * torch.log10((num + eps) / den)      # (S, C)

    # Mask: where reference or estimate has (near-)zero energy → skip
    ref_energy = (reference ** 2).sum(dim=-1)               # (S, C)
    est_energy = (estimate  ** 2).sum(dim=-1)               # (S, C)
    valid = (ref_energy > eps) & (est_energy > eps)         # (S, C)  bool

    # Average over valid channels per source
    sdr_per_ch = sdr_per_ch * valid.float()
    counts = valid.float().sum(dim=-1).clamp(min=1.0)       # (S,)
    return sdr_per_ch.sum(dim=-1) / counts                  # (S,)


def compute_si_sdr(
    reference: torch.Tensor,
    estimate: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    SI-SDR — Scale-Invariant SDR (Le Roux et al., ICASSP 2019).

        Zero-mean both signals first, then:
        s_target = proj(estimate_i → reference_i)
        SI-SDR_i = 10·log10(‖s_target‖² / ‖estimate_i − s_target‖²)

    Fully vectorized over sources × channels.
    """
    ref = reference - reference.mean(dim=-1, keepdim=True)  # (S, C, T)
    est = estimate  - estimate.mean(dim=-1, keepdim=True)   # (S, C, T)

    s_target = _project(est, ref, eps)                      # (S, C, T)
    e_noise  = est - s_target                               # (S, C, T)

    num = (s_target ** 2).sum(dim=-1)                       # (S, C)
    den = (e_noise  ** 2).sum(dim=-1) + eps                 # (S, C)

    si_sdr_per_ch = 10.0 * torch.log10((num + eps) / den)   # (S, C)

    ref_energy = (ref ** 2).sum(dim=-1)
    est_energy = (est ** 2).sum(dim=-1)
    valid = (ref_energy > eps) & (est_energy > eps)

    si_sdr_per_ch = si_sdr_per_ch * valid.float()
    counts = valid.float().sum(dim=-1).clamp(min=1.0)
    return si_sdr_per_ch.sum(dim=-1) / counts               # (S,)


def compute_sir_sar(
    reference: torch.Tensor,
    estimate: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    SIR & SAR — BSS Eval v3, sample-level (no filter).

    For each source i:
        s_target_i  = proj(estimate_i → reference_i)
        e_interf_i  = Σ_{j≠i} proj(estimate_i → reference_j)
        e_artif_i   = estimate_i − s_target_i − e_interf_i

        SIR_i = 10·log10(‖s_target_i‖² / ‖e_interf_i‖²)
        SAR_i = 10·log10(‖estimate_i‖²  / ‖e_artif_i‖²)

    Vectorized over channels; sources loop is unavoidable for cross-projection
    but kept to a single O(S²) inner loop — fast for S=4.

    Args:
        reference: (S, C, T)
        estimate:  (S, C, T)
    Returns:
        sir: (S,),  sar: (S,)
    """
    S, C, T = reference.shape

    # s_target[i]: proj(estimate[i] → reference[i])
    s_target = _project(estimate, reference, eps)           # (S, C, T)

    # e_interf[i]: sum of proj(estimate[i] → reference[j]) for j != i
    e_interf = torch.zeros_like(estimate)                   # (S, C, T)
    for i in range(S):
        for j in range(S):
            if i == j:
                continue
            # estimate[i] projected onto reference[j]
            dot     = (estimate[i] * reference[j]).sum(dim=-1, keepdim=True)   # (C, 1)
            norm_sq = (reference[j] ** 2).sum(dim=-1, keepdim=True) + eps      # (C, 1)
            e_interf[i] += (dot / norm_sq) * reference[j]                      # (C, T)

    e_artif = estimate - s_target - e_interf               # (S, C, T)

    # SIR
    sir_num = (s_target ** 2).sum(dim=-1)                  # (S, C)
    sir_den = (e_interf ** 2).sum(dim=-1) + eps
    sir_ch  = 10.0 * torch.log10((sir_num + eps) / sir_den)

    # SAR
    sar_num = (estimate ** 2).sum(dim=-1)                  # (S, C)
    sar_den = (e_artif  ** 2).sum(dim=-1) + eps
    sar_ch  = 10.0 * torch.log10((sar_num + eps) / sar_den)

    # Mask silent sources
    ref_energy = (reference ** 2).sum(dim=-1)
    est_energy = (estimate  ** 2).sum(dim=-1)
    valid = (ref_energy > eps) & (est_energy > eps)        # (S, C)

    valid_f = valid.float()
    counts  = valid_f.sum(dim=-1).clamp(min=1.0)           # (S,)

    sir = (sir_ch * valid_f).sum(dim=-1) / counts          # (S,)
    sar = (sar_ch * valid_f).sum(dim=-1) / counts          # (S,)
    return sir, sar


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate wrapper
# ─────────────────────────────────────────────────────────────────────────────

def compute_all_metrics_per_source(
    estimates: torch.Tensor,
    sources: torch.Tensor,
    source_names: list[str] = ('drums', 'bass', 'other', 'vocals'),
) -> dict:
    """
    Compute SI-SDR, SDR, SIR, SAR for a single sample.

    Args:
        estimates:    (n_sources, n_channels, T)
        sources:      (n_sources, n_channels, T)
        source_names: list of length n_sources

    Returns:
        dict: {src_name: {'SI-SDR': float, 'SDR': float, 'SIR': float, 'SAR': float}}
    """
    si_sdr_vals         = compute_si_sdr(sources, estimates)        # (S,)
    sdr_vals            = compute_sdr(sources, estimates)           # (S,)
    sir_vals, sar_vals  = compute_sir_sar(sources, estimates)       # (S,), (S,)

    return {
        src: {
            'SI-SDR': si_sdr_vals[i].item(),
            'SDR':    sdr_vals[i].item(),
            'SIR':    sir_vals[i].item(),
            'SAR':    sar_vals[i].item(),
        }
        for i, src in enumerate(source_names)
    }


# ─────────────────────────────────────────────────────────────────────────────
# L1 loss helper
# ─────────────────────────────────────────────────────────────────────────────

def l1_loss_per_source(
    estimates: torch.Tensor,
    sources: torch.Tensor,
    source_names: list[str] = ('drums', 'bass', 'other', 'vocals'),
) -> dict:
    """
    Args:
        estimates: (B, S, C, T)
        sources:   (B, S, C, T)
    Returns:
        dict: {src_name: Tensor(B,)}
    """
    return {
        src: F.l1_loss(estimates[:, i], sources[:, i], reduction='none').mean(dim=(1, 2))
        for i, src in enumerate(source_names)
    }


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation loops
# ─────────────────────────────────────────────────────────────────────────────

def _accumulate_metrics(total, batch_metrics, batch_l1, source_names, batch_size):
    """Add per-sample metrics into running totals (in-place)."""
    for b in range(batch_size):
        m = batch_metrics[b]
        for src in source_names:
            total[src]['SI-SDR'] += m[src]['SI-SDR']
            total[src]['SDR']    += m[src]['SDR']
            total[src]['SIR']    += m[src]['SIR']
            total[src]['SAR']    += m[src]['SAR']
            total[src]['L1']     += batch_l1[src][b].item()


def _make_total(source_names):
    return {src: {'SI-SDR': 0.0, 'SDR': 0.0, 'SIR': 0.0, 'SAR': 0.0, 'L1': 0.0}
            for src in source_names}


def _normalize(total, n, source_names):
    return {src: {k: v / n for k, v in total[src].items()} for src in source_names}


def evaluate_model(model, test_loader, sources_names=None, device='cpu'):
    """Evaluate a standard (non-contrastive) separation model."""
    model.eval()
    total = _make_total(sources_names)
    n = 0

    with torch.no_grad():
        for mix, sources in tqdm(test_loader, desc="Evaluating", unit="batch"):
            mix, sources = mix.to(device), sources.to(device)

            estimates = model(mix)
            if isinstance(estimates, dict):
                estimates = stack_estimate(estimates)

            sources   = center_trim(sources, estimates)
            B         = estimates.shape[0]
            batch_l1  = l1_loss_per_source(estimates, sources, sources_names)

            # Compute metrics per sample in the batch
            batch_metrics = [
                compute_all_metrics_per_source(estimates[b], sources[b], sources_names)
                for b in range(B)
            ]
            _accumulate_metrics(total, batch_metrics, batch_l1, sources_names, B)
            n += B

    return _normalize(total, n, sources_names)


def evaluate_contra_model(model, test_loader, sources_names=None, device='cpu'):
    """Evaluate a contrastive separation model."""
    model.eval()
    model.to(device)
    total = _make_total(sources_names)
    n = 0

    with torch.no_grad():
        for mix, sources in tqdm(test_loader, desc="Evaluating", unit="batch"):
            mix, sources = mix.to(device), sources.to(device)

            _, _, estimates = model.generator(mix)
            sources  = center_trim(sources, estimates)
            B        = estimates.shape[0]
            batch_l1 = l1_loss_per_source(estimates, sources, sources_names)

            batch_metrics = [
                compute_all_metrics_per_source(estimates[b], sources[b], sources_names)
                for b in range(B)
            ]
            _accumulate_metrics(total, batch_metrics, batch_l1, sources_names, B)
            n += B

    return _normalize(total, n, sources_names)


# ─────────────────────────────────────────────────────────────────────────────
# Inference helpers
# ─────────────────────────────────────────────────────────────────────────────

# def inference_model(model, waveform: torch.Tensor, device) -> torch.Tensor:
#     model.eval()
#     with torch.no_grad():
#         estimates = model(waveform.unsqueeze(0).to(device))
#         if isinstance(estimates, dict):
#             estimates = stack_estimate(estimates)
#         return estimates.squeeze(0)

def normalize_estimates(estimates):
    # nếu là dict → stack lại
    if isinstance(estimates, dict):
        # giữ đúng thứ tự source
        keys = ["drums", "bass", "other", "vocals"]
        estimates = torch.stack([estimates[k] for k in keys], dim=0)
        estimates = estimates.permute(1, 0, 2, 3)
    return estimates

def inference_model(
    model,
    waveform: torch.Tensor,   # (C, T)
    device,
    sr=44100,
    segment_sec=config.SEGMENT,
    overlap_sec=config.SEGMENT-1
):
    model.eval()

    segment_len = int(segment_sec * sr)
    overlap_len = int(overlap_sec * sr)
    stride = segment_len - overlap_len

    C, T = waveform.shape

    # 🔥 chạy dummy để biết shape
    with torch.no_grad():
        dummy_out = model(
            waveform[:, :segment_len].unsqueeze(0).to(device)
        )
        dummy_out = normalize_estimates(dummy_out)

    dummy_out = dummy_out.squeeze(0)  # (S, C, L)
    S = dummy_out.shape[0]

    # buffer
    output = torch.zeros(S, C, T)
    weight = torch.zeros(1, 1, T)

    window = torch.hann_window(segment_len).to(device)
    window = window.view(1, 1, -1)

    with torch.no_grad():
        for start in range(0, T, stride):
            end = start + segment_len

            chunk = waveform[:, start:end]

            if chunk.shape[1] < segment_len:
                pad_len = segment_len - chunk.shape[1]
                chunk = torch.nn.functional.pad(chunk, (0, pad_len))

            chunk = chunk.unsqueeze(0).to(device)

            pred = model(chunk)

            # 🔥 normalize ở đây
            pred = normalize_estimates(pred)

            pred = pred.squeeze(0)  # (S,C,L)

            pred = pred * window

            out_end = min(end, T)
            valid_len = out_end - start

            output[:, :, start:out_end] += pred[:, :, :valid_len].cpu()
            weight[:, :, start:out_end] += window[:, :, :valid_len].cpu()

    output = output / (weight + 1e-8)

    return output

# def inference_contra_model(model, waveform: torch.Tensor, device) -> torch.Tensor:
#     model.eval()
#     with torch.no_grad():
#         return model.generator(waveform.unsqueeze(0).to(device)).squeeze(0)
    
    
def inference_contra_model(
    model,
    waveform: torch.Tensor,   # (C, T)
    device,
    sr=44100,
    segment_sec=config.SEGMENT,
    overlap_sec=config.SEGMENT-1
):
    model.eval()

    segment_len = int(segment_sec * sr)
    overlap_len = int(overlap_sec * sr)
    stride = segment_len - overlap_len

    C, T = waveform.shape

    # 🔥 chạy dummy để biết shape
    with torch.no_grad():
        dummy_out = model.generator(
            waveform[:, :segment_len].unsqueeze(0).to(device)
        )
        dummy_out = normalize_estimates(dummy_out)

    dummy_out = dummy_out.squeeze(0)  # (S, C, L)
    S = dummy_out.shape[0]

    # buffer
    output = torch.zeros(S, C, T)
    weight = torch.zeros(1, 1, T)

    window = torch.hann_window(segment_len).to(device)
    window = window.view(1, 1, -1)

    with torch.no_grad():
        for start in range(0, T, stride):
            end = start + segment_len

            chunk = waveform[:, start:end]

            if chunk.shape[1] < segment_len:
                pad_len = segment_len - chunk.shape[1]
                chunk = torch.nn.functional.pad(chunk, (0, pad_len))

            chunk = chunk.unsqueeze(0).to(device)

            pred = model.generator(chunk)

            # 🔥 normalize ở đây
            pred = normalize_estimates(pred)

            pred = pred.squeeze(0)  # (S,C,L)

            pred = pred * window

            out_end = min(end, T)
            valid_len = out_end - start

            output[:, :, start:out_end] += pred[:, :, :valid_len].cpu()
            weight[:, :, start:out_end] += window[:, :, :valid_len].cpu()

    output = output / (weight + 1e-8)

    return output


# ─────────────────────────────────────────────────────────────────────────────
# Export WAV stems
# ─────────────────────────────────────────────────────────────────────────────

def export_test_results(
    model,
    test_root: str,
    output_dir: str = "results",
    source_names: list[str] | None = None,
    sr: int = 44100,
    device: str = "cpu",
    contra: bool = False,
):
    model.eval()
    model.to(device)
    os.makedirs(output_dir, exist_ok=True)

    if source_names is None:
        source_names = ["drums", "bass", "other", "vocals"]

    track_dirs = [d for d in glob.glob(os.path.join(test_root, "*")) if os.path.isdir(d)]
    if not track_dirs:
        print("❌ Không tìm thấy folder bài hát trong test_root!")
        return

    infer_fn = inference_contra_model if contra else inference_model

    for track_dir in tqdm(track_dirs, desc="Processing tracks"):
        track_name = os.path.basename(track_dir)
        mix_path   = os.path.join(track_dir, "mixture.wav")

        if not os.path.exists(mix_path):
            print(f"⚠️  Bỏ qua {track_name}: không có mixture.wav")
            continue

        mix, _ = librosa.load(mix_path, sr=sr, mono=False)
        if mix.ndim == 1:
            mix = np.stack([mix, mix])

        mix_torch = torch.from_numpy(mix).float()
        stems_np  = infer_fn(model, mix_torch, device).cpu().numpy()

        save_dir = os.path.join(output_dir, track_name)
        os.makedirs(save_dir, exist_ok=True)

        sf.write(os.path.join(save_dir, "mixture.wav"), mix.T, sr)
        for i, src in enumerate(source_names):
            sf.write(os.path.join(save_dir, f"{src}.wav"), stems_np[i].T, sr)


# ─────────────────────────────────────────────────────────────────────────────
# Plot & save
# ─────────────────────────────────────────────────────────────────────────────

def plot_metrics_per_metric(
    metrics: dict,
    output_dir: str = "plots",
    model_name: str = "Demucs",
):
    os.makedirs(output_dir, exist_ok=True)
    metric_names = ["SI-SDR", "SDR", "SIR", "SAR", "L1"]
    sources      = list(metrics.keys())
    colors       = ['skyblue', 'salmon', 'lightgreen', 'orange']

    metrics_by_metric = {
        m: {src: metrics[src][m] for src in sources}
        for m in metric_names
    }

    json_path = os.path.join(output_dir, "evaluation.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_by_metric, f, indent=4)
    print(f"💾 Saved metrics JSON → {json_path}")

    for metric in metric_names:
        values = [metrics[src][metric] for src in sources]
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(sources, values, color=colors, edgecolor='black', linewidth=1.2)

        ylabel = f"{metric} Loss" if metric == "L1" else f"{metric} (dB)"
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_xlabel("Source",  fontsize=12, fontweight='bold')
        ax.set_title(f"{metric} per Source — {model_name}", fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        if metric != "L1":
            mn, mx = min(values), max(values)
            pad = 0.2 * (mx - mn) if mx != mn else 1.0
            ax.set_ylim(mn - pad if mn < 0 else 0, mx + pad)

        rng = abs(max(values) - min(values)) if max(values) != min(values) else 1.0
        for bar, v in zip(bars, values):
            h      = bar.get_height()
            offset = 0.02 * rng * (1 if h >= 0 else -1) + (-0.8 if h < 0 else 0)
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                h + offset,
                f'{v:.3f}',
                ha='center',
                va='bottom' if h >= 0 else 'top',
                fontweight='bold',
                fontsize=10,
            )

        plt.tight_layout()
        save_path = os.path.join(output_dir, f"{metric}.png")
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"📊 Saved {metric} plot → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint loaders
# ─────────────────────────────────────────────────────────────────────────────

def load_model_checkpoint(model, checkpoint_path: str, device: str = 'cpu'):
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print(f"✅ Loaded checkpoint from {checkpoint_path}")
    return model


def load_contra_checkpoint(model, checkpoint_path: str, device: str = 'cpu'):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"✅ Loaded Contra checkpoint from {checkpoint_path}")
    return model