# Personalized Background-Voice Suppressor

[![Live Demo on Hugging Face Spaces](https://img.shields.io/badge/🤗%20Live%20Demo-Hugging%20Face%20Spaces-blue)](https://huggingface.co/spaces/saurabh12nxf/just-my-voice)

> **Try it live:** [https://huggingface.co/spaces/saurabh12nxf/just-my-voice](https://huggingface.co/spaces/saurabh12nxf/just-my-voice)

A local **Target Speaker Extraction (TSE)** tool for students and remote workers taking calls from shared rooms. Given a 5–10 second clean reference clip of your voice and a mixed room recording (containing your voice plus another person talking), it extracts your voice and suppresses the background speaker.

Built on PyTorch, TorchAudio, and the [WeSep (`wesep_2024`)](https://github.com/wenet-e2e/wesep/tree/wesep_2024) `BSRNN + ECAPA-TDNN` architecture, with a local Gradio UI (supporting in-browser microphone recording and file upload) and reproducible PyTorch fine-tuning and evaluation scripts.

---

## How It Works

1. **Preprocessing (`src/infer.py`):** Converts audio to mono float32, resamples to `16000 Hz`, and trims silence from the reference clip using Silero VAD.
2. **Voiceprint Encoding:** `ECAPA_TDNN_GLOB_c512` (frozen, 6.19M params) converts 80-bin mel filterbanks of your reference clip into a 192-D speaker embedding.
3. **Speaker-Conditioned Separation:** `BSRNN` (Band-Split RNN, 21.43M params) splits the mixture’s complex STFT (`win=512`, `stride=128`) into frequency subbands, multiplies in the speaker embedding, and predicts a complex time-frequency mask to reconstruct only the target speaker.

---

## Project Structure

- `app.py` — Gradio web UI (mic recording + file upload, VAD/normalization toggles, side-by-side playback, ZeroGPU support)
- `packages.txt` — Linux system dependencies (`ffmpeg`, `libportaudio2`) for Hugging Face Spaces
- `src/infer.py` — Reusable `VoiceExtractor` inference & preprocessing module
- `src/prepare_librispeech_mix.py` — Speaker-disjoint LibriSpeech `dev-clean` mixture generator
- `src/metrics.py` — Pure-PyTorch SI-SDR loss, SI-SDR (dB), and pause-suppression metric
- `src/train_finetune.py` — PyTorch fine-tuning loop with train/val tracking & curve plotting
- `src/evaluate.py` — Held-out evaluation comparing Wiener denoiser, pretrained WeSep, and fine-tuned WeSep
- `src/live_mic.py` — Chunked overlap-add streaming prototype, Windows device checker, and RTF/latency simulator
- `scripts/verify_milestone1.py` — Sanity check for sample WAVs and speaker embedding cosine similarity
- `models/wesep_english/` — Local copy of WeSep pretrained English checkpoint (`config.yaml`, `avg_model.pt`)

---

## Setup (Windows / CPU)

Tested on Windows 11 (`x86_64`, 16-core CPU, Python 3.11.7) using `uv`:

```powershell
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

> **Note on CPU threading:** `wespeaker`'s diarization module sets `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` at import time. `src/infer.py`, `src/train_finetune.py`, `src/evaluate.py`, and `src/live_mic.py` restore `torch.set_num_threads(min(8, os.cpu_count() or 4))` after import, cutting CPU batch inference/training time roughly in half.

On first launch, `src/infer.py` automatically downloads the pretrained English checkpoint (`bsrnn_ecapa_vox1`) to `~/.wesep/english/` if `models/wesep_english/` is not present locally.

---

## Run the Gradio Demo

```powershell
.venv\Scripts\python.exe app.py
```

Open **http://127.0.0.1:7860** in your browser. Record (or upload) a 5–10 s clean clip of your voice in Box 1 and a mixed clip in Box 2, then click **Extract My Voice**. Runs are saved under `outputs/ui_runs/`.

---

## Dataset Sources & Attribution

- **WeSep `wesep_2024` & Pretrained Model (`bsrnn_ecapa_vox1`):** [wenet-e2e/wesep (`wesep_2024` branch)](https://github.com/wenet-e2e/wesep/tree/wesep_2024) (Apache-2.0), trained on VoxCeleb1 clean online mixtures. Demo sample clips in `samples/wesep_demo/` come from [`wenet-e2e/wesep-tse-2speaker-demo`](https://huggingface.co/spaces/wenet-e2e/wesep-tse-2speaker-demo).
- **LibriSpeech `dev-clean`:** [OpenSLR #12](https://www.openslr.org/12/), Vassil Panayotov (2014), licensed under **CC BY 4.0** (`data/librispeech/LibriSpeech/LICENSE.TXT`). Contains 40 speakers (20 F, 20 M, 2,703 FLAC files at 16 kHz).
  - Split strictly **by speaker** before creating 3.0 s mixtures (`SNR ∈ [-5, +5] dB`, same-gender emphasis, and 1.0–1.4 s target pauses on ~35% of clips):
    - **Train:** 28 speakers (`120` mixtures)
    - **Validation:** 6 speakers (`30` mixtures)
    - **Test (held-out):** 6 speakers (`40` mixtures)
- **Real Laptop-Mic Set:** 1 consenting target speaker (`samples/my_ref.wav`, 9.42 s @ 44.1 kHz mono) and 6 real room recordings (`12.36 s`–`28.08 s`) covering English overlap, Hinglish code-switching, louder background speaker, target pauses, and similar-voice / phone-speaker playback.

---

## Reproducible Training & Evaluation Commands

1. **Generate speaker-split mixtures:**
   ```powershell
   .venv\Scripts\python.exe src\prepare_librispeech_mix.py --train_num 120 --val_num 30 --test_num 40 --seed 42
   ```

2. **Fine-tuning experiments (PyTorch, negative SI-SDR loss):**
   - *Experiment 1 (overfit baseline, 16 clips, `lr=1e-4`, `last1_mask` unfrozen):*
     ```powershell
     .venv\Scripts\python.exe -u -m src.train_finetune --epochs 3 --max_train 16 --max_val 12 --batch_size 2 --chunk_seconds 2.0 --lr 1e-4 --unfreeze last1_mask --out_model_dir models/wesep_finetuned --exp_dir outputs/finetune_exp
     ```
   - *Experiment 2 (regularized, 32 clips, `lr=2e-5`, `weight_decay=1e-3`, `mask` unfrozen):*
     ```powershell
     .venv\Scripts\python.exe -u -m src.train_finetune --epochs 2 --max_train 32 --max_val 12 --batch_size 2 --chunk_seconds 2.0 --lr 2e-5 --weight_decay 1e-3 --unfreeze mask --out_model_dir models/wesep_finetuned_v2 --last_model_dir outputs/finetune_exp2/last_model --exp_dir outputs/finetune_exp2
     ```

3. **Held-out evaluation (40 LibriSpeech test clips + 6 real laptop-mic clips):**
   ```powershell
   .venv\Scripts\python.exe -u -m src.evaluate --pretrained_dir models/wesep_english --finetuned_dir outputs/finetune_exp2/last_model --out_dir outputs/eval_report
   ```

---

## Measured Results

### 1. Synthetic Held-Out Test Set (`40` mixtures, `6` unseen speakers)

| Model | Overall SI-SDRi (dB) | Negative SNR (<0 dB, n=17) | Same-Gender (n=28) | Target Pause (n=20) | Pause Suppression (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Standard Wiener Denoiser** | `-0.01` | `-0.14` | `+0.04` | `-0.06` | `-0.42` |
| **Pretrained WeSep (`BSRNN + ECAPA`)** | **`+16.81`** | **`+18.52`** | `+16.44` | **`+17.88`** | `-41.96` |
| **Fine-tuned WeSep (`Exp 2, Epoch 2`)** | **`+16.81`** | `+18.52` | **`+16.45`** | `+17.87` | **`-42.03`** |

- **Key takeaway 1:** Target-speaker extraction outperforms a non-personalized spectral denoiser by **+16.8 dB SI-SDRi** (`+16.81 dB` vs `-0.01 dB`), because a blind denoiser cannot tell two voices apart.
- **Key takeaway 2 (Honest training outcome):** In Experiment 1 (`16` clips, `lr=1e-4`), train SI-SDRi rose `+16.41 -> +19.69 dB` while validation dropped `+17.61 -> +17.19 dB` (clear overfitting). Lowering `lr` to `2e-5`, doubling data to `32` clips, and unfreezing only the mask heads (Experiment 2) eliminated overfitting (`val` held steady at `+17.61 dB`, pause suppression improved `-36.41 -> -36.49 dB` on val and `-41.96 -> -42.03 dB` on test), showing that the pretrained VoxCeleb1 checkpoint is already near saturation on clean studio mixtures.

![Experiment 1 Overfitting Curve](assets/exp1_learning_curves.png)
![Experiment 2 Regularized Curve](assets/exp2_learning_curves.png)
- **Representative saved cases (`outputs/eval_report/synthetic_examples/`):**
  - **Best (`test_0017`, `-3.5 dB` SNR, cross-gender, target pause):** `+24.28 dB` (pretrained) / `+24.23 dB` (fine-tuned) vs `-0.38 dB` (denoiser).
  - **Worst (`test_0000`, `+1.48 dB` SNR, same-gender `3081` vs `1462`):** `+4.44 dB` (pretrained) / `+4.55 dB` (fine-tuned) — mirroring real-world similar-voice difficulty.
  - **Largest gain (`test_0004`, `+3.69 dB` SNR, same-gender):** `+16.28 -> +16.45 dB` (`+0.17 dB`).

### 2. Real Laptop-Mic Evaluation (`6` clips, `12.36 s`–`28.08 s`, English & Hinglish)

Saved side-by-side WAVs in `outputs/eval_report/real_eval/`:
- Both pretrained and fine-tuned WeSep raised the fraction of quiet/suppressed 20 ms frames across all 6 recordings (e.g., clip `125504`: `17.4% -> 57.8%`; pause clip `131319`: `46.3% -> 70.5%` pretrained / `73.9%` fine-tuned) and extracted intelligible English and Hinglish speech during overlap.
- Qualitatively, the pretrained English model left small residual leakage during target pauses and produced dull, muffled audio when separating acoustically similar / phone-recorded voices of the same speaker.

---

## Limitations & Next Steps

1. **Not real-time yet:** The `BSRNN` separator uses bidirectional LSTMs over full sequences (`~5 s` CPU for a 4 s clip), so it cannot yet run low-latency live streaming without switching to a causal/chunked architecture (Milestone 5).
2. **Similar-voice & phone-speaker degradation:** When the interfering speaker has very similar pitch/timbre or phone-speaker coloration, spectral masking becomes ambiguous and dulls the target voice.
3. **Clean fine-tuning saturation:** Small-scale CPU fine-tuning on anechoic LibriSpeech `dev-clean` matches rather than beats the VoxCeleb1 baseline (`+0.003 dB` overall); meaningful real-mic improvement would require GPU training with room impulse responses (reverb), mic coloration, and multi-accent/Hinglish mixtures.

---

## Live Microphone Streaming Feasibility (Milestone 5)

Implemented in `src/live_mic.py` (precomputes the target speaker embedding once, processes overlapping chunks via cross-faded overlap-add without per-chunk peak normalization, and checks Windows `sounddevice` inputs/outputs):

```powershell
.venv\Scripts\python.exe -u -m src.live_mic --list-devices --simulate-manifest data/mixtures/test_manifest.json --max-clips 5 --window-sec 1.0 --hop-sec 0.75
```

Measured on 5 test clips (`window=1.00 s`, `hop=0.75 s`, `overlap=0.25 s`, Windows 11 host CPU):
- **Full-clip vs. chunked SI-SDRi:** `+14.38 dB` -> **`+10.83 dB`** (`-3.55 dB` chunking penalty)
- **Compute per hop:** `0.673 s` -> **Real-Time Factor (`RTF`) = `0.90×`**, **Min E2E latency = `1.67 s`** (`1.00 s` buffer + `0.67 s` compute; fast enough for local mic-to-headphones testing, though `1.67 s` lag and thin `10%` CPU margin mean live meeting calls still require a CUDA GPU or a causal streaming model)
- **Virtual microphone on Windows:** No virtual cable was installed (`sounddevice` listed `AB13X USB Audio`, Intel mic array, and Realtek speakers). Routing into Zoom/Meet requires installing **VB-CABLE** (`CABLE Input` as Python output -> `CABLE Output` as meeting app microphone), and true low-latency calls require a causal stateful streaming model (unidirectional RNN/conv carrying hidden states per 10–32 ms frame).
