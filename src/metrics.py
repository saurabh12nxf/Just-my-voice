"""Audio separation metrics and PyTorch losses (pure PyTorch / NumPy)."""

from __future__ import annotations

import numpy as np
import torch


def si_sdr_torch(
    estimate: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute Scale-Invariant SDR (in dB) per batch element.

    Args:
        estimate: [..., T] predicted waveform.
        target:   [..., T] clean ground-truth target waveform.
    Returns:
        [...] tensor of SI-SDR values in dB (higher is better).
    """
    est_zm = estimate - estimate.mean(dim=-1, keepdim=True)
    tgt_zm = target - target.mean(dim=-1, keepdim=True)

    tgt_energy = torch.sum(tgt_zm ** 2, dim=-1, keepdim=True) + eps
    dot = torch.sum(est_zm * tgt_zm, dim=-1, keepdim=True)
    s_target = (dot / tgt_energy) * tgt_zm
    e_noise = est_zm - s_target

    signal_power = torch.sum(s_target ** 2, dim=-1) + eps
    noise_power = torch.sum(e_noise ** 2, dim=-1) + eps
    return 10.0 * torch.log10(signal_power / noise_power)


def si_sdr_loss(estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Differentiable negative SI-SDR loss (lower is better)."""
    return -si_sdr_torch(estimate, target).mean()


def si_sdr_np(estimate: np.ndarray, target: np.ndarray) -> float:
    """Convenience NumPy wrapper returning scalar SI-SDR in dB."""
    est_t = torch.from_numpy(np.asarray(estimate, dtype=np.float32)).unsqueeze(0)
    tgt_t = torch.from_numpy(np.asarray(target, dtype=np.float32)).unsqueeze(0)
    return float(si_sdr_torch(est_t, tgt_t).item())


def pause_suppression_db(
    estimate: np.ndarray,
    mixture: np.ndarray,
    target: np.ndarray,
    silence_thresh: float = 1e-5,
) -> float | None:
    """Measure residual energy reduction (dB) during target-silent regions.

    Returns negative dB when the model suppresses the interferer during pauses
    (e.g. -15 dB means output RMS is 15 dB quieter than mixture RMS in pauses).
    """
    silent_mask = np.abs(target) <= silence_thresh
    if int(np.sum(silent_mask)) < 1600:  # at least 0.1 s of silence
        return None
    est_rms = float(np.sqrt(np.mean(estimate[silent_mask] ** 2) + 1e-12))
    mix_rms = float(np.sqrt(np.mean(mixture[silent_mask] ** 2) + 1e-12))
    return 20.0 * float(np.log10(est_rms / mix_rms))
