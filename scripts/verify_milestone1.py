"""Verify Milestone 1 inputs and extracted outputs on disk."""

from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import wesep


FILES = [
    ("input_mixture", "outputs/milestone1/input_mixture.wav"),
    ("input_reference_spk1", "outputs/milestone1/input_reference_spk1.wav"),
    ("input_reference_spk2", "outputs/milestone1/input_reference_spk2.wav"),
    ("extracted_spk1", "outputs/milestone1/extracted_spk1.wav"),
    ("extracted_spk2", "outputs/milestone1/extracted_spk2.wav"),
]


def summarize_wav(path: Path) -> dict:
    audio, sr = sf.read(path, dtype="float32")
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    samples = audio.shape[0]
    duration = samples / sr
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio ** 2)))
    return {
        "sr": sr,
        "channels": channels,
        "duration": duration,
        "peak": peak,
        "rms": rms,
    }


def speaker_embedding(extractor, wav_path: Path) -> torch.Tensor:
    pcm, sr = torchaudio.load(str(wav_path), normalize=True)
    if pcm.size(0) > 1:
        pcm = pcm.mean(dim=0, keepdim=True)
    if sr != extractor.resample_rate:
        pcm = torchaudio.transforms.Resample(sr, extractor.resample_rate)(pcm)
    feats = extractor.compute_fbank(pcm, sample_rate=extractor.resample_rate, cmn=True)
    with torch.no_grad():
        out = extractor.model.spk_model(feats.unsqueeze(0))
        emb = out[-1] if isinstance(out, tuple) else out
    return F.normalize(emb, dim=-1)


def main() -> None:
    print("=== Audio Summary ===")
    for label, rel_path in FILES:
        path = Path(rel_path)
        info = summarize_wav(path)
        print(
            f"{label:22s} | sr={info['sr']} Hz | ch={info['channels']} | "
            f"dur={info['duration']:.2f}s | peak={info['peak']:.3f} | rms={info['rms']:.4f}"
        )

    extractor = wesep.load_model_local("models/wesep_english")
    extractor.set_device("cpu")

    emb_ref1 = speaker_embedding(extractor, Path("outputs/milestone1/input_reference_spk1.wav"))
    emb_ref2 = speaker_embedding(extractor, Path("outputs/milestone1/input_reference_spk2.wav"))
    emb_ext1 = speaker_embedding(extractor, Path("outputs/milestone1/extracted_spk1.wav"))
    emb_ext2 = speaker_embedding(extractor, Path("outputs/milestone1/extracted_spk2.wav"))

    print("\n=== Speaker Embedding Cosine Similarity ===")
    print(f"cos(extracted_spk1, ref_spk1) = {F.cosine_similarity(emb_ext1, emb_ref1).item():.4f}")
    print(f"cos(extracted_spk1, ref_spk2) = {F.cosine_similarity(emb_ext1, emb_ref2).item():.4f}")
    print(f"cos(extracted_spk2, ref_spk2) = {F.cosine_similarity(emb_ext2, emb_ref2).item():.4f}")
    print(f"cos(extracted_spk2, ref_spk1) = {F.cosine_similarity(emb_ext2, emb_ref1).item():.4f}")
    print(f"cos(extracted_spk1, extracted_spk2) = {F.cosine_similarity(emb_ext1, emb_ext2).item():.4f}")


if __name__ == "__main__":
    main()
