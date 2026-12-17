"""Create speaker-disjoint LibriSpeech 2-speaker mixtures for Milestone 3 & 4."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf


LIBRISPEECH_DIR = Path("data/librispeech/LibriSpeech")
DEV_CLEAN_DIR = LIBRISPEECH_DIR / "dev-clean"
SPEAKERS_TXT = LIBRISPEECH_DIR / "SPEAKERS.TXT"
OUT_DIR = Path("data/mixtures")

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 3 * SAMPLE_RATE  # 3.0 seconds = 48,000 samples


@dataclass
class SpeakerInfo:
    speaker_id: str
    gender: str
    utterances: List[Path]


def load_dev_clean_speakers() -> List[SpeakerInfo]:
    """Read dev-clean speakers, genders, and FLAC paths."""
    gender_map: Dict[str, str] = {}
    for line in SPEAKERS_TXT.read_text(encoding="utf-8").splitlines():
        if line.startswith(";") or not line.strip():
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[2] == "dev-clean":
            gender_map[parts[0]] = parts[1]

    speakers: List[SpeakerInfo] = []
    for spk_dir in sorted(DEV_CLEAN_DIR.iterdir()):
        if not spk_dir.is_dir():
            continue
        spk_id = spk_dir.name
        utts = sorted(spk_dir.rglob("*.flac"))
        if len(utts) >= 4:
            speakers.append(
                SpeakerInfo(
                    speaker_id=spk_id,
                    gender=gender_map.get(spk_id, "U"),
                    utterances=utts,
                )
            )
    return speakers


def split_speakers_by_gender(
    speakers: List[SpeakerInfo],
    seed: int = 42,
) -> Dict[str, List[SpeakerInfo]]:
    """Split 40 dev-clean speakers into disjoint train (28), val (6), test (6)."""
    rng = random.Random(seed)
    females = [s for s in speakers if s.gender == "F"]
    males = [s for s in speakers if s.gender == "M"]
    rng.shuffle(females)
    rng.shuffle(males)

    train = females[:14] + males[:14]
    val = females[14:17] + males[14:17]
    test = females[17:20] + males[17:20]

    train_ids = {s.speaker_id for s in train}
    val_ids = {s.speaker_id for s in val}
    test_ids = {s.speaker_id for s in test}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    return {"train": train, "val": val, "test": test}


def _read_flac_16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == SAMPLE_RATE, f"Expected 16kHz in LibriSpeech, got {sr} for {path}"
    return audio


def _extract_active_segment(
    audio: np.ndarray,
    length: int,
    rng: random.Random,
) -> np.ndarray:
    """Return a segment of `length` samples, preferring higher-energy speech windows."""
    if len(audio) <= length:
        out = np.zeros(length, dtype=np.float32)
        out[: len(audio)] = audio
        return out

    # Pick the best of 5 random windows by RMS so we avoid long book-reading pauses.
    best_seg = None
    best_rms = -1.0
    max_start = len(audio) - length
    for _ in range(5):
        start = rng.randint(0, max_start)
        seg = audio[start : start + length]
        rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
        if rms > best_rms:
            best_rms = rms
            best_seg = seg
    return best_seg.copy()


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def create_split_mixtures(
    split_name: str,
    speakers: List[SpeakerInfo],
    num_examples: int,
    seed: int,
    out_root: Path,
) -> List[dict]:
    """Generate (mixture, target, enroll) WAV triplets and manifest records."""
    rng = random.Random(seed)
    split_dir = out_root / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    by_gender = {
        "F": [s for s in speakers if s.gender == "F"],
        "M": [s for s in speakers if s.gender == "M"],
    }

    records: List[dict] = []
    for idx in range(num_examples):
        tgt_spk = rng.choice(speakers)

        # 50% same-gender pairs to stress similar-voice separation; 50% cross-gender.
        same_gender = rng.random() < 0.5
        if same_gender and len(by_gender.get(tgt_spk.gender, [])) >= 2:
            pool = [s for s in by_gender[tgt_spk.gender] if s.speaker_id != tgt_spk.speaker_id]
        else:
            pool = [s for s in speakers if s.speaker_id != tgt_spk.speaker_id]
        int_spk = rng.choice(pool)

        # Choose two distinct utterances for target: one for mixture, one for enrollment.
        tgt_mix_path, tgt_enroll_path = rng.sample(tgt_spk.utterances, 2)
        int_mix_path = rng.choice(int_spk.utterances)

        tgt_raw = _read_flac_16k(tgt_mix_path)
        enroll_raw = _read_flac_16k(tgt_enroll_path)
        int_raw = _read_flac_16k(int_mix_path)

        target = _extract_active_segment(tgt_raw, CHUNK_SAMPLES, rng)
        interferer = _extract_active_segment(int_raw, CHUNK_SAMPLES, rng)
        # Enrollment: up to 6 seconds from a separate utterance of the target speaker.
        enroll = enroll_raw[: 6 * SAMPLE_RATE].copy()

        # On 35% of examples, insert a 1.0–1.4s target pause while interferer keeps talking.
        has_pause = rng.random() < 0.35
        if has_pause:
            pause_len = rng.randint(int(1.0 * SAMPLE_RATE), int(1.4 * SAMPLE_RATE))
            pause_start = rng.randint(int(0.4 * SAMPLE_RATE), CHUNK_SAMPLES - pause_len - int(0.4 * SAMPLE_RATE))
            target[pause_start : pause_start + pause_len] = 0.0

        # Scale interferer relative to active target RMS at SNR in [-5, +5] dB.
        snr_db = round(rng.uniform(-5.0, 5.0), 2)
        tgt_active_rms = _rms(target[np.abs(target) > 1e-4]) if np.any(np.abs(target) > 1e-4) else _rms(target)
        int_rms = _rms(interferer)
        desired_int_rms = tgt_active_rms / (10.0 ** (snr_db / 20.0))
        interferer = interferer * (desired_int_rms / max(int_rms, 1e-8))

        mixture = target + interferer
        peak = float(np.max(np.abs(mixture)))
        if peak > 0.95:
            scale = 0.95 / peak
            mixture = mixture * scale
            target = target * scale

        utt_id = f"{split_name}_{idx:04d}"
        mix_out = split_dir / f"{utt_id}_mix.wav"
        tgt_out = split_dir / f"{utt_id}_target.wav"
        enr_out = split_dir / f"{utt_id}_enroll.wav"

        sf.write(str(mix_out), mixture.astype(np.float32), SAMPLE_RATE)
        sf.write(str(tgt_out), target.astype(np.float32), SAMPLE_RATE)
        sf.write(str(enr_out), enroll.astype(np.float32), SAMPLE_RATE)

        records.append(
            {
                "id": utt_id,
                "split": split_name,
                "target_speaker": tgt_spk.speaker_id,
                "target_gender": tgt_spk.gender,
                "interferer_speaker": int_spk.speaker_id,
                "interferer_gender": int_spk.gender,
                "same_gender": tgt_spk.gender == int_spk.gender,
                "snr_db": snr_db,
                "has_target_pause": has_pause,
                "mix_path": str(mix_out).replace("\\", "/"),
                "target_path": str(tgt_out).replace("\\", "/"),
                "enroll_path": str(enr_out).replace("\\", "/"),
            }
        )

    manifest_path = out_root / f"{split_name}_manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare speaker-split LibriSpeech mixtures.")
    parser.add_argument("--train_num", type=int, default=120)
    parser.add_argument("--val_num", type=int, default=30)
    parser.add_argument("--test_num", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    speakers = load_dev_clean_speakers()
    splits = split_speakers_by_gender(speakers, seed=args.seed)

    split_summary = {
        k: sorted([s.speaker_id for s in v]) for k, v in splits.items()
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "speaker_splits.json").write_text(
        json.dumps(split_summary, indent=2), encoding="utf-8"
    )

    counts = {"train": args.train_num, "val": args.val_num, "test": args.test_num}
    for i, (name, spk_list) in enumerate(splits.items()):
        recs = create_split_mixtures(
            split_name=name,
            speakers=spk_list,
            num_examples=counts[name],
            seed=args.seed + 100 * (i + 1),
            out_root=OUT_DIR,
        )
        same_g = sum(r["same_gender"] for r in recs)
        pauses = sum(r["has_target_pause"] for r in recs)
        print(
            f"{name:5s}: {len(spk_list):2d} speakers | {len(recs):3d} mixtures | "
            f"same-gender={same_g}/{len(recs)} | target-pause={pauses}/{len(recs)}"
        )


if __name__ == "__main__":
    main()
