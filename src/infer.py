"""Reusable target-speaker extraction inference wrapper around WeSep."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Tuple, Union

import numpy as np
from silero_vad import get_speech_timestamps
import soundfile as sf
import torch
import torchaudio
import wesep

# Restore CPU threads after wespeaker sets OMP/MKL_NUM_THREADS=1 at import time.
torch.set_num_threads(min(8, os.cpu_count() or 4))


DEFAULT_MODEL_DIR = Path("models/wesep_english")


@contextmanager
def _allow_wesep_checkpoint_load():
    """PyTorch >= 2.6 defaults torch.load(..., weights_only=True), which rejects
    older wesep_2024 checkpoints. Temporarily set weights_only=False for trusted loads.
    """
    orig_load = torch.load

    def _compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _compat_load
    try:
        yield
    finally:
        torch.load = orig_load


@dataclass
class ExtractionResult:
    """Outputs and audio diagnostics from one extraction run."""

    extracted_audio: np.ndarray
    original_audio: np.ndarray
    sample_rate: int
    mix_orig_sr: int
    mix_orig_channels: int
    ref_orig_sr: int
    ref_orig_channels: int
    ref_speech_seconds: float
    elapsed_seconds: float


def _load_raw_audio(path: Path) -> Tuple[torch.Tensor, int]:
    """Load an audio file as float32 [channels, samples], using ffmpeg if needed."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        # soundfile returns [samples, channels]; PyTorch/TorchAudio expect [channels, samples].
        pcm = torch.from_numpy(data.T.copy())
        return pcm, int(sr)
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(path),
                "-f",
                "wav",
                "-acodec",
                "pcm_f32le",
                str(tmp_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise ValueError(
                    f"Could not decode audio file '{path.name}': {proc.stderr.strip()}"
                )
            data, sr = sf.read(str(tmp_path), dtype="float32", always_2d=True)
            pcm = torch.from_numpy(data.T.copy())
            return pcm, int(sr)
        finally:
            tmp_path.unlink(missing_ok=True)


def preprocess_audio(
    pcm: torch.Tensor,
    orig_sr: int,
    target_sr: int,
) -> Tuple[torch.Tensor, int, int]:
    """Convert to mono float32 [1, samples] and resample to target_sr."""
    if pcm.ndim == 1:
        pcm = pcm.unsqueeze(0)
    orig_channels = int(pcm.shape[0])
    pcm = pcm.to(torch.float32)

    if orig_channels > 1:
        pcm = pcm.mean(dim=0, keepdim=True)

    if orig_sr != target_sr:
        pcm = torchaudio.transforms.Resample(orig_freq=orig_sr, new_freq=target_sr)(pcm)

    return pcm, orig_sr, orig_channels


def trim_reference_with_vad(
    pcm_16k: torch.Tensor,
    vad_model,
    sample_rate: int = 16000,
    min_speech_seconds: float = 0.5,
) -> Tuple[torch.Tensor, float]:
    """Keep only voiced segments in the enrollment audio using Silero VAD."""
    segments = get_speech_timestamps(
        pcm_16k,
        vad_model,
        sampling_rate=sample_rate,
        return_seconds=True,
    )
    if not segments:
        raise ValueError(
            "No speech was detected in your reference clip. Please speak clearly for 5–10 seconds."
        )

    chunks = []
    for seg in segments:
        start = int(seg["start"] * sample_rate)
        end = int(seg["end"] * sample_rate)
        if end > start:
            chunks.append(pcm_16k[:, start:end])

    if not chunks:
        raise ValueError("Reference clip contained no usable voiced frames.")

    voiced = torch.cat(chunks, dim=1)
    voiced_seconds = float(voiced.shape[1]) / float(sample_rate)
    if voiced_seconds < min_speech_seconds:
        raise ValueError(
            f"Only {voiced_seconds:.2f}s of speech detected in reference clip; record at least 3–5 seconds."
        )
    return voiced, voiced_seconds


class VoiceExtractor:
    """Reusable wrapper for WeSep target speaker extraction."""

    def __init__(
        self,
        model_dir: Union[str, Path] = DEFAULT_MODEL_DIR,
        device: str = "cpu",
    ) -> None:
        self.model_dir = Path(model_dir)
        has_local = (self.model_dir / "avg_model.pt").exists() and (
            self.model_dir / "config.yaml"
        ).exists()
        with _allow_wesep_checkpoint_load():
            if has_local:
                self.extractor = wesep.load_model_local(str(self.model_dir))
            elif self.model_dir == DEFAULT_MODEL_DIR:
                # Fresh clone / Hugging Face Spaces fallback: downloads pretrained English model.
                self.extractor = wesep.load_model("english")
            else:
                raise FileNotFoundError(
                    f"Model checkpoint not found in '{self.model_dir}'."
                )
        self.extractor.set_device(device)
        # We run mono conversion and VAD explicitly in preprocess_audio / trim_reference_with_vad.
        self.extractor.set_vad(False)
        self.sample_rate = int(self.extractor.resample_rate)

    def extract_from_tensors(
        self,
        mix_pcm: torch.Tensor,
        mix_sr: int,
        ref_pcm: torch.Tensor,
        ref_sr: int,
        apply_vad: bool = True,
        output_norm: bool = True,
    ) -> ExtractionResult:
        """Run target speaker extraction on in-memory audio tensors."""
        t0 = time.perf_counter()

        mix_mono, mix_orig_sr, mix_orig_channels = preprocess_audio(
            mix_pcm, mix_sr, self.sample_rate
        )
        ref_mono, ref_orig_sr, ref_orig_channels = preprocess_audio(
            ref_pcm, ref_sr, self.sample_rate
        )

        if mix_mono.shape[1] < int(0.25 * self.sample_rate):
            raise ValueError("Mixture audio is too short (under 0.25 seconds).")

        if apply_vad:
            ref_for_model, ref_speech_seconds = trim_reference_with_vad(
                ref_mono, self.extractor.vad, sample_rate=self.sample_rate
            )
        else:
            ref_for_model = ref_mono
            ref_speech_seconds = float(ref_mono.shape[1]) / float(self.sample_rate)

        self.extractor.set_output_norm(output_norm)
        speech = self.extractor.extract_speech_from_pcm(
            mix_mono,
            self.sample_rate,
            ref_for_model,
            self.sample_rate,
        )
        if speech is None:
            raise RuntimeError("WeSep extractor returned None.")

        extracted_np = speech[0].detach().cpu().numpy().astype(np.float32)
        original_np = mix_mono[0].detach().cpu().numpy().astype(np.float32)

        elapsed = time.perf_counter() - t0
        return ExtractionResult(
            extracted_audio=extracted_np,
            original_audio=original_np,
            sample_rate=self.sample_rate,
            mix_orig_sr=mix_orig_sr,
            mix_orig_channels=mix_orig_channels,
            ref_orig_sr=ref_orig_sr,
            ref_orig_channels=ref_orig_channels,
            ref_speech_seconds=ref_speech_seconds,
            elapsed_seconds=elapsed,
        )

    def extract_from_files(
        self,
        mix_path: Union[str, Path],
        ref_path: Union[str, Path],
        apply_vad: bool = True,
        output_norm: bool = True,
    ) -> ExtractionResult:
        """Load two audio files from disk and extract the target speaker."""
        mix_pcm, mix_sr = _load_raw_audio(Path(mix_path))
        ref_pcm, ref_sr = _load_raw_audio(Path(ref_path))
        return self.extract_from_tensors(
            mix_pcm=mix_pcm,
            mix_sr=mix_sr,
            ref_pcm=ref_pcm,
            ref_sr=ref_sr,
            apply_vad=apply_vad,
            output_norm=output_norm,
        )


def save_wav(audio: np.ndarray, sample_rate: int, out_path: Union[str, Path]) -> Path:
    """Save a 1D float audio array as a mono WAV file."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sample_rate)
    return path


@lru_cache(maxsize=2)
def get_extractor(
    model_dir: str = str(DEFAULT_MODEL_DIR),
    device: str = "cpu",
) -> VoiceExtractor:
    """Cache the loaded model across Gradio requests."""
    return VoiceExtractor(model_dir=model_dir, device=device)
