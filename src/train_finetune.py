"""Fine-tune WeSep BSRNN separator on speaker-split LibriSpeech mixtures in PyTorch."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
import wesep

# wespeaker's diarization module forces OMP/MKL_NUM_THREADS=1 on import; restore multi-threading.
torch.set_num_threads(min(8, os.cpu_count() or 4))

from src.metrics import pause_suppression_db, si_sdr_loss, si_sdr_np, si_sdr_torch


class MixtureDataset(Dataset):
    """Loads pre-generated (mix, target, enroll) WAV triplets."""

    def __init__(
        self,
        manifest_path: Path,
        max_examples: int | None = None,
        chunk_seconds: float = 2.0,
        seed: int = 42,
    ) -> None:
        records = json.loads(manifest_path.read_text(encoding="utf-8"))
        if max_examples is not None and max_examples < len(records):
            rng = random.Random(seed)
            records = rng.sample(records, max_examples)
        self.records = records
        self.chunk_samples = int(chunk_seconds * 16000)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        mix, _ = sf.read(rec["mix_path"], dtype="float32")
        tgt, _ = sf.read(rec["target_path"], dtype="float32")

        # Center crop to chunk_samples (keeps pauses centered when present).
        if self.chunk_samples < len(mix):
            start = (len(mix) - self.chunk_samples) // 2
            mix = mix[start : start + self.chunk_samples]
            tgt = tgt[start : start + self.chunk_samples]

        enr, _ = sf.read(rec["enroll_path"], dtype="float32")
        # Tile/crop enrollment to 4.0s so ECAPA-TDNN sees real speech without zero-padding.
        target_enr_len = 4 * 16000
        if len(enr) < target_enr_len:
            reps = (target_enr_len // len(enr)) + 1
            enr = np.tile(enr, reps)
        enr = enr[:target_enr_len]
        return {
            "id": rec["id"],
            "mix": torch.from_numpy(mix),
            "target": torch.from_numpy(tgt),
            "enroll": torch.from_numpy(enr),
            "snr_db": rec["snr_db"],
            "same_gender": rec["same_gender"],
            "has_target_pause": rec["has_target_pause"],
        }


def make_collate_fn(extractor):
    """Compute padded 80-bin mel filterbanks for variable-length enrollment clips."""

    def collate_fn(batch: List[dict]) -> dict:
        mix_batch = torch.stack([b["mix"] for b in batch], dim=0)
        tgt_batch = torch.stack([b["target"] for b in batch], dim=0)

        fbanks = []
        max_frames = 0
        for b in batch:
            enr = b["enroll"].unsqueeze(0)
            fb = extractor.compute_fbank(
                enr, sample_rate=extractor.resample_rate, cmn=True
            )
            fbanks.append(fb)
            max_frames = max(max_frames, fb.shape[0])

        padded_fb = torch.zeros(len(batch), max_frames, fbanks[0].shape[1], dtype=torch.float32)
        for i, fb in enumerate(fbanks):
            padded_fb[i, : fb.shape[0]] = fb

        return {
            "ids": [b["id"] for b in batch],
            "mix": mix_batch,
            "target": tgt_batch,
            "fbank": padded_fb,
            "has_target_pause": [b["has_target_pause"] for b in batch],
        }

    return collate_fn


def configure_trainable_layers(model: torch.nn.Module, mode: str) -> Tuple[int, int]:
    """Freeze speaker encoder & early layers; unfreeze selected separator layers."""
    for p in model.parameters():
        p.requires_grad_(False)

    if mode == "mask":
        for p in model.mask.parameters():
            p.requires_grad_(True)
    elif mode == "last1_mask":
        for p in model.separator.separation[5:].parameters():
            p.requires_grad_(True)
        for p in model.mask.parameters():
            p.requires_grad_(True)
    elif mode == "last2_mask":
        for p in model.separator.separation[4:].parameters():
            p.requires_grad_(True)
        for p in model.mask.parameters():
            p.requires_grad_(True)
    elif mode == "all_sep":
        for name, p in model.named_parameters():
            if not name.startswith("spk_model."):
                p.requires_grad_(True)
    else:
        raise ValueError(f"Unknown unfreeze mode: {mode}")

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
) -> Dict[str, float]:
    """Evaluate average SI-SDR loss, SI-SDR (dB), SI-SDRi (dB), and pause suppression."""
    model.eval()
    losses: List[float] = []
    sisdrs: List[float] = []
    sisdris: List[float] = []
    pause_dbs: List[float] = []

    for batch in loader:
        mix = batch["mix"]
        tgt = batch["target"]
        fbank = batch["fbank"]

        est, _ = model(mix, fbank)
        loss = si_sdr_loss(est, tgt)
        losses.append(float(loss.item()))

        est_sisdr = si_sdr_torch(est, tgt)
        mix_sisdr = si_sdr_torch(mix, tgt)
        sisdri = est_sisdr - mix_sisdr

        sisdrs.extend(est_sisdr.tolist())
        sisdris.extend(sisdri.tolist())

        est_np = est.cpu().numpy()
        mix_np = mix.cpu().numpy()
        tgt_np = tgt.cpu().numpy()
        for i in range(len(est_np)):
            p_db = pause_suppression_db(est_np[i], mix_np[i], tgt_np[i])
            if p_db is not None:
                pause_dbs.append(p_db)

    return {
        "loss": float(np.mean(losses)),
        "si_sdr_db": float(np.mean(sisdrs)),
        "si_sdri_db": float(np.mean(sisdris)),
        "pause_supp_db": float(np.mean(pause_dbs)) if pause_dbs else 0.0,
    }


def save_wesep_checkpoint(model: torch.nn.Module, base_dir: Path, out_dir: Path) -> None:
    """Save weights in WeSep's avg_model.pt format alongside config.yaml."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(base_dir / "config.yaml", out_dir / "config.yaml")
    torch.save({"models": [model.state_dict()]}, out_dir / "avg_model.pt")


def plot_learning_curves(history: List[dict], out_path: Path) -> None:
    """Plot training & validation loss and SI-SDRi curves across epochs."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train"]["loss"] for h in history]
    val_loss = [h["val"]["loss"] for h in history]
    train_sdri = [h["train"]["si_sdri_db"] for h in history]
    val_sdri = [h["val"]["si_sdri_db"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss (-SI-SDR)")
    axes[0].plot(epochs, val_loss, marker="s", label="Val Loss (-SI-SDR)")
    axes[0].set_title("Training vs Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (lower is better)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_sdri, marker="o", label="Train SI-SDRi (dB)")
    axes[1].plot(epochs, val_sdri, marker="s", label="Val SI-SDRi (dB)")
    axes[1].set_title("SI-SDR Improvement (dB)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("SI-SDRi (dB, higher is better)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune WeSep BSRNN on LibriSpeech mixtures.")
    parser.add_argument("--base_model_dir", type=str, default="models/wesep_english")
    parser.add_argument("--out_model_dir", type=str, default="models/wesep_finetuned")
    parser.add_argument("--last_model_dir", type=str, default="")
    parser.add_argument("--exp_dir", type=str, default="outputs/finetune_exp")
    parser.add_argument("--train_manifest", type=str, default="data/mixtures/train_manifest.json")
    parser.add_argument("--val_manifest", type=str, default="data/mixtures/val_manifest.json")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--chunk_seconds", type=float, default=2.0)
    parser.add_argument("--max_train", type=int, default=24)
    parser.add_argument("--max_val", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--unfreeze", type=str, default="last1_mask")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    base_dir = Path(args.base_model_dir)
    out_dir = Path(args.out_model_dir)
    exp_dir = Path(args.exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    extractor = wesep.load_model_local(str(base_dir))
    model = extractor.model
    trainable_params, total_params = configure_trainable_layers(model, args.unfreeze)
    print(
        f"Loaded {base_dir} | unfreeze={args.unfreeze} | "
        f"trainable={trainable_params:,} / {total_params:,} params",
        flush=True,
    )

    collate_fn = make_collate_fn(extractor)
    train_ds = MixtureDataset(
        Path(args.train_manifest),
        max_examples=args.max_train,
        chunk_seconds=args.chunk_seconds,
        seed=args.seed,
    )
    val_ds = MixtureDataset(
        Path(args.val_manifest),
        max_examples=args.max_val,
        chunk_seconds=args.chunk_seconds,
        seed=args.seed + 1,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1
    )

    history: List[dict] = []

    # Epoch 0: evaluate untouched pretrained checkpoint first.
    t0 = time.perf_counter()
    val_init = evaluate(model, val_loader)
    train_init = evaluate(model, train_loader)
    print(
        f"Epoch 0 (Pretrained) | train_loss={train_init['loss']:.3f} (SI-SDRi={train_init['si_sdri_db']:+.2f} dB) | "
        f"val_loss={val_init['loss']:.3f} (SI-SDRi={val_init['si_sdri_db']:+.2f} dB, "
        f"pause={val_init['pause_supp_db']:+.2f} dB) | eval_time={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    history.append({"epoch": 0, "train": train_init, "val": val_init, "lr": args.lr})

    best_val_loss = val_init["loss"]
    save_wesep_checkpoint(model, base_dir, out_dir)

    for epoch in range(1, args.epochs + 1):
        model.train()
        if hasattr(model, "spk_model"):
            model.spk_model.eval()
        ep_t0 = time.perf_counter()
        batch_losses: List[float] = []
        batch_sisdris: List[float] = []

        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            mix = batch["mix"]
            tgt = batch["target"]
            fbank = batch["fbank"]

            est, _ = model(mix, fbank)
            loss = si_sdr_loss(est, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=5.0
            )
            optimizer.step()

            with torch.no_grad():
                sisdri = (si_sdr_torch(est, tgt) - si_sdr_torch(mix, tgt)).mean().item()
            batch_losses.append(float(loss.item()))
            batch_sisdris.append(float(sisdri))
            print(
                f"  epoch {epoch}/{args.epochs} step {step}/{len(train_loader)} | "
                f"batch_loss={loss.item():.3f} | batch_SI-SDRi={sisdri:+.2f} dB",
                flush=True,
            )

        scheduler.step()
        train_metrics = {
            "loss": float(np.mean(batch_losses)),
            "si_sdri_db": float(np.mean(batch_sisdris)),
        }
        val_metrics = evaluate(model, val_loader)
        ep_time = time.perf_counter() - ep_t0

        improved = val_metrics["loss"] < best_val_loss
        if improved:
            best_val_loss = val_metrics["loss"]
            save_wesep_checkpoint(model, base_dir, out_dir)

        print(
            f"Epoch {epoch} done ({ep_time:.1f}s) | train_loss={train_metrics['loss']:.3f} "
            f"(SI-SDRi={train_metrics['si_sdri_db']:+.2f} dB) | "
            f"val_loss={val_metrics['loss']:.3f} (SI-SDRi={val_metrics['si_sdri_db']:+.2f} dB, "
            f"pause={val_metrics['pause_supp_db']:+.2f} dB) | best={improved}",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "lr": scheduler.get_last_lr()[0],
                "best_saved": improved,
            }
        )
        (exp_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        plot_learning_curves(history, exp_dir / "learning_curves.png")

    if args.last_model_dir:
        save_wesep_checkpoint(model, base_dir, Path(args.last_model_dir))
    print(f"Finished! Best val_loss={best_val_loss:.3f} saved to {out_dir}")


if __name__ == "__main__":
    main()
