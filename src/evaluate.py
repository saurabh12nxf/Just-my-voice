"""Evaluate pretrained vs fine-tuned WeSep (plus a standard spectral denoiser) on held-out sets."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Dict, List

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.infer import VoiceExtractor, save_wav
from src.metrics import pause_suppression_db, si_sdr_np

torch.set_num_threads(min(8, os.cpu_count() or 4))


def spectral_denoiser_baseline(mix: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Simple non-personalized Wiener spectral-gating denoiser baseline.

    Estimates stationary background floor from the quietest 20% STFT frames
    and applies a smooth Wiener gain mask (has no knowledge of target speaker).
    """
    x = torch.from_numpy(mix.astype(np.float32))
    win = 512
    hop = 128
    window = torch.hann_window(win)
    spec = torch.stft(x, n_fft=win, hop_length=hop, window=window, return_complex=True)
    mag = spec.abs()
    power = mag ** 2  # [F, T]

    frame_energy = power.mean(dim=0)
    k = max(1, int(0.2 * frame_energy.numel()))
    quiet_idx = torch.topk(frame_energy, k=k, largest=False).indices
    noise_psd = power[:, quiet_idx].mean(dim=1, keepdim=True)

    # Classic Wiener filter gain with gentle floor to avoid musical-noise artifacts.
    gain = torch.clamp((power - 1.2 * noise_psd) / (power + 1e-8), min=0.1, max=1.0)
    est_spec = spec * gain
    est = torch.istft(est_spec, n_fft=win, hop_length=hop, window=window, length=len(mix))
    return est.numpy().astype(np.float32)


@torch.no_grad()
def speaker_cosine(extractor: VoiceExtractor, wav_a: np.ndarray, wav_b: np.ndarray) -> float:
    """Compute ECAPA-TDNN cosine similarity between two 16 kHz mono waveforms."""
    def _embed(wav: np.ndarray) -> torch.Tensor:
        pcm = torch.from_numpy(wav.astype(np.float32)).unsqueeze(0)
        fb = extractor.extractor.compute_fbank(pcm, sample_rate=16000, cmn=True)
        out = extractor.extractor.model.spk_model(fb.unsqueeze(0))
        emb = out[-1] if isinstance(out, tuple) else out
        return F.normalize(emb, dim=-1)

    return float(F.cosine_similarity(_embed(wav_a), _embed(wav_b)).item())


def evaluate_librispeech_test(
    manifest_path: Path,
    pretrained: VoiceExtractor,
    finetuned: VoiceExtractor,
    out_dir: Path,
    max_clips: int | None = None,
) -> dict:
    """Compare pretrained, fine-tuned, and denoiser on held-out LibriSpeech mixtures."""
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    if max_clips is not None:
        records = records[:max_clips]

    per_clip: List[dict] = []
    for rec in records:
        mix, sr = sf.read(rec["mix_path"], dtype="float32")
        tgt, _ = sf.read(rec["target_path"], dtype="float32")
        enr, _ = sf.read(rec["enroll_path"], dtype="float32")

        mix_t = torch.from_numpy(mix).unsqueeze(0)
        enr_t = torch.from_numpy(enr).unsqueeze(0)

        res_pre = pretrained.extract_from_tensors(
            mix_t, sr, enr_t, sr, apply_vad=False, output_norm=False
        )
        res_ft = finetuned.extract_from_tensors(
            mix_t, sr, enr_t, sr, apply_vad=False, output_norm=False
        )
        den = spectral_denoiser_baseline(mix, sr)

        sisdr_mix = si_sdr_np(mix, tgt)
        sisdr_den = si_sdr_np(den, tgt)
        sisdr_pre = si_sdr_np(res_pre.extracted_audio, tgt)
        sisdr_ft = si_sdr_np(res_ft.extracted_audio, tgt)

        pause_pre = pause_suppression_db(res_pre.extracted_audio, mix, tgt)
        pause_ft = pause_suppression_db(res_ft.extracted_audio, mix, tgt)
        pause_den = pause_suppression_db(den, mix, tgt)

        per_clip.append(
            {
                "id": rec["id"],
                "target_speaker": rec["target_speaker"],
                "interferer_speaker": rec["interferer_speaker"],
                "snr_db": rec["snr_db"],
                "same_gender": rec["same_gender"],
                "has_target_pause": rec["has_target_pause"],
                "mix_sisdr": sisdr_mix,
                "denoiser_sisdri": sisdr_den - sisdr_mix,
                "pretrained_sisdri": sisdr_pre - sisdr_mix,
                "finetuned_sisdri": sisdr_ft - sisdr_mix,
                "delta_ft_vs_pre": sisdr_ft - sisdr_pre,
                "pause_supp_denoiser_db": pause_den,
                "pause_supp_pretrained_db": pause_pre,
                "pause_supp_finetuned_db": pause_ft,
                "mix_path": rec["mix_path"],
                "target_path": rec["target_path"],
                "enroll_path": rec["enroll_path"],
            }
        )

    def _agg(rows: List[dict]) -> dict:
        if not rows:
            return {}
        p_pre = [r["pause_supp_pretrained_db"] for r in rows if r["pause_supp_pretrained_db"] is not None]
        p_ft = [r["pause_supp_finetuned_db"] for r in rows if r["pause_supp_finetuned_db"] is not None]
        p_den = [r["pause_supp_denoiser_db"] for r in rows if r["pause_supp_denoiser_db"] is not None]
        return {
            "count": len(rows),
            "denoiser_sisdri_db": round(float(np.mean([r["denoiser_sisdri"] for r in rows])), 3),
            "pretrained_sisdri_db": round(float(np.mean([r["pretrained_sisdri"] for r in rows])), 3),
            "finetuned_sisdri_db": round(float(np.mean([r["finetuned_sisdri"] for r in rows])), 3),
            "delta_ft_vs_pre_db": round(float(np.mean([r["delta_ft_vs_pre"] for r in rows])), 3),
            "pause_supp_denoiser_db": round(float(np.mean(p_den)), 2) if p_den else None,
            "pause_supp_pretrained_db": round(float(np.mean(p_pre)), 2) if p_pre else None,
            "pause_supp_finetuned_db": round(float(np.mean(p_ft)), 2) if p_ft else None,
        }

    unique_speakers = sorted(
        {r["target_speaker"] for r in per_clip} | {r["interferer_speaker"] for r in per_clip}
    )

    # Save representative successes & failures (by fine-tuned SI-SDRi and gain over pretrained).
    examples_dir = out_dir / "synthetic_examples"
    examples_dir.mkdir(parents=True, exist_ok=True)
    sorted_by_ft = sorted(per_clip, key=lambda r: r["finetuned_sisdri"])
    sorted_by_delta = sorted(per_clip, key=lambda r: r["delta_ft_vs_pre"])
    chosen = {
        "worst_finetuned": sorted_by_ft[0],
        "best_finetuned": sorted_by_ft[-1],
        "largest_improvement": sorted_by_delta[-1],
        "largest_regression": sorted_by_delta[0],
    }

    saved_examples = {}
    for tag, rec in chosen.items():
        case_dir = examples_dir / f"{tag}_{rec['id']}"
        case_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(rec["mix_path"], case_dir / "mixture.wav")
        shutil.copy2(rec["target_path"], case_dir / "clean_target.wav")
        shutil.copy2(rec["enroll_path"], case_dir / "enroll.wav")

        mix, sr = sf.read(rec["mix_path"], dtype="float32")
        enr, _ = sf.read(rec["enroll_path"], dtype="float32")
        mix_t = torch.from_numpy(mix).unsqueeze(0)
        enr_t = torch.from_numpy(enr).unsqueeze(0)

        pre_wav = pretrained.extract_from_tensors(mix_t, sr, enr_t, sr, apply_vad=False, output_norm=True).extracted_audio
        ft_wav = finetuned.extract_from_tensors(mix_t, sr, enr_t, sr, apply_vad=False, output_norm=True).extracted_audio
        den_wav = spectral_denoiser_baseline(mix, sr)

        save_wav(pre_wav, sr, case_dir / "pretrained.wav")
        save_wav(ft_wav, sr, case_dir / "finetuned.wav")
        save_wav(den_wav, sr, case_dir / "denoiser.wav")
        saved_examples[tag] = {
            "id": rec["id"],
            "snr_db": rec["snr_db"],
            "same_gender": rec["same_gender"],
            "has_target_pause": rec["has_target_pause"],
            "pretrained_sisdri": round(rec["pretrained_sisdri"], 2),
            "finetuned_sisdri": round(rec["finetuned_sisdri"], 2),
            "denoiser_sisdri": round(rec["denoiser_sisdri"], 2),
            "dir": str(case_dir).replace("\\", "/"),
        }

    return {
        "num_clips": len(per_clip),
        "num_speakers": len(unique_speakers),
        "speakers": unique_speakers,
        "overall": _agg(per_clip),
        "negative_snr": _agg([r for r in per_clip if r["snr_db"] < 0]),
        "same_gender": _agg([r for r in per_clip if r["same_gender"]]),
        "target_pause": _agg([r for r in per_clip if r["has_target_pause"]]),
        "representative_examples": saved_examples,
        "per_clip": per_clip,
    }


def evaluate_real_clips(
    real_mix_paths: List[Path],
    ref_path: Path,
    pretrained: VoiceExtractor,
    finetuned: VoiceExtractor,
    out_dir: Path,
) -> dict:
    """Run pretrained, fine-tuned, and denoiser on real laptop-mic clips."""
    real_dir = out_dir / "real_eval"
    real_dir.mkdir(parents=True, exist_ok=True)
    ref_res = pretrained.extract_from_files(real_mix_paths[0], ref_path, apply_vad=True, output_norm=False)
    ref_wav, _ = sf.read(str(ref_path), dtype="float32")
    if ref_wav.ndim > 1:
        ref_wav = ref_wav.mean(axis=1)

    results = []
    for mix_path in real_mix_paths:
        res_pre = pretrained.extract_from_files(mix_path, ref_path, apply_vad=True, output_norm=True)
        res_ft = finetuned.extract_from_files(mix_path, ref_path, apply_vad=True, output_norm=True)
        den_wav = spectral_denoiser_baseline(res_pre.original_audio, res_pre.sample_rate)

        stem = mix_path.stem.replace("_original_mono16k", "")
        case_dir = real_dir / stem
        case_dir.mkdir(parents=True, exist_ok=True)
        save_wav(res_pre.original_audio, res_pre.sample_rate, case_dir / "mixture.wav")
        save_wav(res_pre.extracted_audio, res_pre.sample_rate, case_dir / "pretrained.wav")
        save_wav(res_ft.extracted_audio, res_ft.sample_rate, case_dir / "finetuned.wav")
        save_wav(den_wav, res_pre.sample_rate, case_dir / "denoiser.wav")

        cos_mix = speaker_cosine(pretrained, res_pre.original_audio, ref_wav)
        cos_pre = speaker_cosine(pretrained, res_pre.extracted_audio, ref_wav)
        cos_ft = speaker_cosine(pretrained, res_ft.extracted_audio, ref_wav)
        cos_den = speaker_cosine(pretrained, den_wav, ref_wav)

        # Quiet-frame attenuation: fraction of 20ms frames < 5% of median active RMS.
        def _quiet_fraction(wav: np.ndarray) -> float:
            frame = 320
            n = len(wav) // frame
            if n == 0:
                return 0.0
            rms = np.sqrt(np.mean(wav[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
            thresh = 0.05 * np.max(rms)
            return round(float(np.mean(rms < thresh)), 3)

        results.append(
            {
                "clip": stem,
                "duration_sec": round(len(res_pre.original_audio) / res_pre.sample_rate, 2),
                "cos_sim_to_ref": {
                    "mixture": round(cos_mix, 4),
                    "denoiser": round(cos_den, 4),
                    "pretrained": round(cos_pre, 4),
                    "finetuned": round(cos_ft, 4),
                },
                "quiet_frame_ratio": {
                    "mixture": _quiet_fraction(res_pre.original_audio),
                    "pretrained": _quiet_fraction(res_pre.extracted_audio),
                    "finetuned": _quiet_fraction(res_ft.extracted_audio),
                },
                "dir": str(case_dir).replace("\\", "/"),
            }
        )

    del ref_res
    return {
        "num_real_clips": len(results),
        "reference_clip": str(ref_path).replace("\\", "/"),
        "clips": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pretrained vs fine-tuned WeSep models.")
    parser.add_argument("--pretrained_dir", type=str, default="models/wesep_english")
    parser.add_argument("--finetuned_dir", type=str, default="models/wesep_finetuned")
    parser.add_argument("--test_manifest", type=str, default="data/mixtures/test_manifest.json")
    parser.add_argument("--real_ref", type=str, default="samples/my_ref.wav")
    parser.add_argument("--out_dir", type=str, default="outputs/eval_report")
    parser.add_argument("--max_test_clips", type=int, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    pretrained = VoiceExtractor(args.pretrained_dir, device="cpu")
    finetuned = VoiceExtractor(args.finetuned_dir, device="cpu")

    synth_report = evaluate_librispeech_test(
        Path(args.test_manifest),
        pretrained=pretrained,
        finetuned=finetuned,
        out_dir=out_dir,
        max_clips=args.max_test_clips,
    )

    real_mixes = sorted(
        p for p in Path("outputs/ui_runs").glob("*_original_mono16k.wav")
        if "121444" not in p.name
    )
    real_report = {}
    if real_mixes and Path(args.real_ref).exists():
        real_report = evaluate_real_clips(
            real_mixes,
            ref_path=Path(args.real_ref),
            pretrained=pretrained,
            finetuned=finetuned,
            out_dir=out_dir,
        )

    report = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "synthetic_test": synth_report,
        "real_test": real_report,
    }
    report_path = out_dir / "eval_results.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    ov = synth_report["overall"]
    print(
        f"Synthetic Test ({synth_report['num_clips']} clips, {synth_report['num_speakers']} speakers): "
        f"Denoiser={ov['denoiser_sisdri_db']:+.2f} dB | "
        f"Pretrained={ov['pretrained_sisdri_db']:+.2f} dB | "
        f"Fine-tuned={ov['finetuned_sisdri_db']:+.2f} dB "
        f"(delta={ov['delta_ft_vs_pre_db']:+.2f} dB)"
    )
    if real_report:
        print(f"Real Eval ({real_report['num_real_clips']} laptop-mic clips) saved to {out_dir / 'real_eval'}")
    print(f"Full report written to {report_path}")


if __name__ == "__main__":
    main()
