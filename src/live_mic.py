"""Live microphone & chunked streaming prototype for Personalized Background-Voice Suppressor."""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import queue
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
import wesep

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.infer import preprocess_audio, trim_reference_with_vad, _load_raw_audio
from src.metrics import si_sdr_np

torch.set_num_threads(min(8, os.cpu_count() or 4))


class ChunkedStreamExtractor:
    """Overlap-add chunked wrapper around WeSep BSRNN with precomputed speaker embedding."""

    def __init__(
        self,
        model_dir: str | Path = "models/wesep_english",
        ref_path: str | Path = "samples/my_ref.wav",
        window_sec: float = 1.0,
        hop_sec: float = 0.75,
        apply_vad: bool = True,
    ) -> None:
        assert 0.5 * window_sec <= hop_sec <= window_sec, "hop_sec must be in [0.5*window_sec, window_sec]"
        self.sr = 16000
        self.window_sec = window_sec
        self.hop_sec = hop_sec
        self.win_samples = int(round(window_sec * self.sr))
        self.hop_samples = int(round(hop_sec * self.sr))
        self.overlap_samples = self.win_samples - self.hop_samples

        self.extractor = wesep.load_model_local(str(model_dir))
        self.model = self.extractor.model
        self.model.eval()
        self.hann_window = torch.hann_window(self.model.win)
        self.spk_cond = None
        if ref_path is not None:
            self.set_reference(ref_path, apply_vad=apply_vad)

        # Cross-fade weights for overlap region between consecutive chunks.
        if self.overlap_samples > 0:
            ramp = np.linspace(0.0, 1.0, self.overlap_samples, dtype=np.float32)
            self.fade_in = ramp
            self.fade_out = 1.0 - ramp
        else:
            self.fade_in = np.array([], dtype=np.float32)
            self.fade_out = np.array([], dtype=np.float32)

    def set_reference(self, ref_path: str | Path, apply_vad: bool = True) -> None:
        """Compute and cache the target speaker embedding once."""
        ref_pcm, ref_sr = _load_raw_audio(Path(ref_path))
        ref_mono, _, _ = preprocess_audio(ref_pcm, ref_sr, self.sr)
        if apply_vad:
            ref_mono, _ = trim_reference_with_vad(ref_mono, self.extractor.vad, self.sr)

        with torch.no_grad():
            fbank = self.extractor.compute_fbank(ref_mono, sample_rate=self.sr, cmn=True)
            out = self.model.spk_model(fbank.unsqueeze(0))
            emb = out[-1] if isinstance(out, tuple) else out
            self.spk_cond = self.model.spk_transform(emb).unsqueeze(1).unsqueeze(3)

    @torch.no_grad()
    def process_window(self, chunk: np.ndarray) -> np.ndarray:
        """Run BSRNN separator on a single [win_samples] window using cached speaker embedding."""
        x = torch.from_numpy(chunk.astype(np.float32)).unsqueeze(0)
        m = self.model
        spec = torch.stft(
            x,
            n_fft=m.win,
            hop_length=m.stride,
            window=self.hann_window,
            return_complex=True,
        )
        spec_ri = torch.stack([spec.real, spec.imag], dim=1)
        sub_spec = []
        sub_mix = []
        band_idx = 0
        for bw in m.band_width:
            sub_spec.append(spec_ri[:, :, band_idx : band_idx + bw].contiguous())
            sub_mix.append(spec[:, band_idx : band_idx + bw])
            band_idx += bw

        feats = torch.stack(
            [bn(sub_spec[i].view(1, m.band_width[i] * 2, -1)) for i, bn in enumerate(m.BN)],
            dim=1,
        )
        sep_out = m.separator(feats, self.spk_cond, torch.tensor(1))

        est_bands = []
        for i, mask_fn in enumerate(m.mask):
            out = mask_fn(sep_out[:, i]).view(1, 2, 2, m.band_width[i], -1)
            mask = out[:, 0] * torch.sigmoid(out[:, 1])
            real = sub_mix[i].real * mask[:, 0] - sub_mix[i].imag * mask[:, 1]
            imag = sub_mix[i].real * mask[:, 1] + sub_mix[i].imag * mask[:, 0]
            est_bands.append(torch.complex(real, imag))

        est_spec = torch.cat(est_bands, dim=1)
        wav = torch.istft(
            est_spec,
            n_fft=m.win,
            hop_length=m.stride,
            window=self.hann_window,
            length=x.shape[1],
        )
        # Do NOT peak-normalize per chunk to avoid volume pumping during pauses.
        return np.clip(wav[0].cpu().numpy(), -0.99, 0.99).astype(np.float32)

    def stream_offline(self, audio: np.ndarray) -> Tuple[np.ndarray, List[float]]:
        """Simulate chunked streaming over a full waveform and return output + per-hop times."""
        orig_len = len(audio)
        pad_tail = (self.hop_samples - ((orig_len - self.win_samples) % self.hop_samples)) % self.hop_samples
        if orig_len < self.win_samples:
            pad_tail = self.win_samples - orig_len
        padded = np.concatenate([audio, np.zeros(pad_tail, dtype=np.float32)])

        out = np.zeros(len(padded), dtype=np.float32)
        compute_times: List[float] = []
        prev_tail: Optional[np.ndarray] = None

        pos = 0
        while pos + self.win_samples <= len(padded):
            win = padded[pos : pos + self.win_samples]
            t0 = time.perf_counter()
            est = self.process_window(win)
            compute_times.append(time.perf_counter() - t0)

            if prev_tail is None or self.overlap_samples == 0:
                out[pos : pos + self.win_samples] = est
            else:
                out[pos : pos + self.overlap_samples] = (
                    prev_tail * self.fade_out + est[: self.overlap_samples] * self.fade_in
                )
                out[pos + self.overlap_samples : pos + self.win_samples] = est[self.overlap_samples :]

            if self.overlap_samples > 0:
                prev_tail = est[-self.overlap_samples :].copy()
            pos += self.hop_samples

        return out[:orig_len], compute_times


def list_audio_devices() -> None:
    """Print available Windows audio devices and check for virtual microphones."""
    devices = sd.query_devices()
    print("=== Windows Audio Devices ===")
    print(devices)
    virtual = [
        d["name"]
        for d in devices
        if any(k in d["name"].lower() for k in ("cable", "virtual", "voicemeeter"))
    ]
    print("\n=== Virtual Microphone Check ===")
    if virtual:
        print("Detected virtual audio device(s):", virtual)
    else:
        print(
            "No virtual audio cable detected (e.g. VB-CABLE 'CABLE Input / CABLE Output').\n"
            "You can still test mic -> headphones locally, or install VB-CABLE to route into Zoom/Meet."
        )


def simulate_manifest(
    manifest_path: Path,
    model_dir: str,
    window_sec: float,
    hop_sec: float,
    max_clips: int,
) -> None:
    """Compare full-clip vs chunked streaming quality and measure RTF/latency."""
    records = json.loads(manifest_path.read_text(encoding="utf-8"))[:max_clips]
    streamer = ChunkedStreamExtractor(
        model_dir=model_dir,
        ref_path=None,
        window_sec=window_sec,
        hop_sec=hop_sec,
        apply_vad=False,
    )
    full_scores, chunk_scores, all_times = [], [], []

    for rec in records:
        mix, sr = sf.read(rec["mix_path"], dtype="float32")
        tgt, _ = sf.read(rec["target_path"], dtype="float32")
        mix_sisdr = si_sdr_np(mix, tgt)

        streamer.set_reference(rec["enroll_path"], apply_vad=False)
        res_full = streamer.extractor.extract_speech_from_pcm(
            torch.from_numpy(mix).unsqueeze(0),
            sr,
            torch.from_numpy(sf.read(rec["enroll_path"], dtype="float32")[0]).unsqueeze(0),
            sr,
        )
        full_wav = res_full[0].numpy()
        chunk_wav, hop_times = streamer.stream_offline(mix)

        full_scores.append(si_sdr_np(full_wav, tgt) - mix_sisdr)
        chunk_scores.append(si_sdr_np(chunk_wav, tgt) - mix_sisdr)
        all_times.extend(hop_times)

    avg_compute = float(np.mean(all_times))
    rtf = avg_compute / hop_sec
    e2e_latency = window_sec + avg_compute
    print(f"\n=== Chunked Streaming Simulation ({len(records)} test clips) ===")
    print(f"Window={window_sec:.2f}s | Hop={hop_sec:.2f}s | Overlap={window_sec - hop_sec:.2f}s")
    print(f"Full-clip SI-SDRi : {np.mean(full_scores):+.2f} dB")
    print(f"Chunked   SI-SDRi : {np.mean(chunk_scores):+.2f} dB (quality diff: {np.mean(chunk_scores)-np.mean(full_scores):+.2f} dB)")
    print(f"Avg compute / hop : {avg_compute:.3f}s")
    print(f"Real-Time Factor  : {rtf:.2f}x ({'REAL-TIME OK (<1.0)' if rtf < 1.0 else 'NOT REAL-TIME ON CPU (>=1.0)'})")
    print(f"Min E2E latency   : {e2e_latency:.2f}s (window_buffer + compute)")


def run_live_mic(
    model_dir: str,
    ref_path: str,
    input_device: Optional[int],
    output_device: Optional[int],
    window_sec: float,
    hop_sec: float,
) -> None:
    """Capture live mic audio in chunks and write cleaned audio to output/virtual cable."""
    streamer = ChunkedStreamExtractor(
        model_dir=model_dir,
        ref_path=ref_path,
        window_sec=window_sec,
        hop_sec=hop_sec,
        apply_vad=True,
    )
    in_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=8)
    out_q: deque[float] = deque()
    ring = np.zeros(streamer.win_samples, dtype=np.float32)
    prev_tail: Optional[np.ndarray] = None
    hop_acc: List[np.ndarray] = []
    acc_len = 0

    def audio_callback(indata, outdata, frames, _time_info, status):
        if status:
            print(f"[audio status] {status}", file=sys.stderr)
        mono_in = indata[:, 0].copy()
        try:
            in_q.put_nowait(mono_in)
        except queue.Full:
            # Drop oldest block if CPU cannot keep up instead of growing latency unbounded.
            try:
                in_q.get_nowait()
                in_q.put_nowait(mono_in)
            except queue.Empty:
                pass

        for i in range(frames):
            outdata[i, 0] = out_q.popleft() if out_q else 0.0

    print(
        f"Starting live stream (16 kHz mono, window={window_sec}s, hop={hop_sec}s). "
        "Press Ctrl+C to stop."
    )
    with sd.Stream(
        samplerate=streamer.sr,
        blocksize=1024,
        channels=1,
        dtype="float32",
        device=(input_device, output_device),
        callback=audio_callback,
    ):
        try:
            while True:
                block = in_q.get()
                hop_acc.append(block)
                acc_len += len(block)
                if acc_len < streamer.hop_samples:
                    continue

                new_audio = np.concatenate(hop_acc)
                hop_chunk = new_audio[: streamer.hop_samples]
                leftover = new_audio[streamer.hop_samples :]
                hop_acc = [leftover] if len(leftover) > 0 else []
                acc_len = len(leftover)

                ring = np.roll(ring, -streamer.hop_samples)
                ring[-streamer.hop_samples :] = hop_chunk

                t0 = time.perf_counter()
                est = streamer.process_window(ring)
                dt = time.perf_counter() - t0

                if prev_tail is None or streamer.overlap_samples == 0:
                    emit = est[: streamer.hop_samples]
                else:
                    blend = (
                        prev_tail * streamer.fade_out
                        + est[: streamer.overlap_samples] * streamer.fade_in
                    )
                    emit = np.concatenate([blend, est[streamer.overlap_samples : streamer.hop_samples]])
                if streamer.overlap_samples > 0:
                    prev_tail = est[streamer.hop_samples :].copy()

                out_q.extend(emit.tolist())
                rtf = dt / hop_sec
                print(
                    f"chunk processed in {dt:.3f}s | RTF={rtf:.2f} | "
                    f"{'OK' if rtf < 1.0 else 'LAG/DROPPING'}",
                    flush=True,
                )
        except KeyboardInterrupt:
            print("\nStopped live stream.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 5 live mic & chunked streaming tool.")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--simulate-manifest", type=str, default="")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--model-dir", type=str, default="models/wesep_english")
    parser.add_argument("--ref", type=str, default="samples/my_ref.wav")
    parser.add_argument("--input-device", type=int, default=None)
    parser.add_argument("--output-device", type=int, default=None)
    parser.add_argument("--window-sec", type=float, default=1.0)
    parser.add_argument("--hop-sec", type=float, default=0.75)
    parser.add_argument("--max-clips", type=int, default=5)
    args = parser.parse_args()

    if args.list_devices:
        list_audio_devices()
    if args.simulate_manifest:
        simulate_manifest(
            Path(args.simulate_manifest),
            model_dir=args.model_dir,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            max_clips=args.max_clips,
        )
    if args.live:
        run_live_mic(
            model_dir=args.model_dir,
            ref_path=args.ref,
            input_device=args.input_device,
            output_device=args.output_device,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
        )


if __name__ == "__main__":
    main()
