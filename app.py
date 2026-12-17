"""Gradio local web demo for Personalized Background-Voice Suppressor."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import gradio as gr

from src.infer import ExtractionResult, get_extractor, save_wav


UI_OUTPUT_DIR = Path("outputs/ui_runs")


def run_extraction(
    reference_path: str | None,
    mixture_path: str | None,
    apply_vad: bool,
    output_norm: bool,
):
    """Run WeSep target-speaker extraction for the Gradio UI."""
    if not reference_path:
        raise gr.Error("Please record or upload your clean reference clip first (Clip 1).")
    if not mixture_path:
        raise gr.Error("Please record or upload the mixed room clip (Clip 2).")

    extractor = get_extractor()
    try:
        result: ExtractionResult = extractor.extract_from_files(
            mix_path=mixture_path,
            ref_path=reference_path,
            apply_vad=apply_vad,
            output_norm=output_norm,
        )
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    orig_out = save_wav(
        result.original_audio,
        result.sample_rate,
        UI_OUTPUT_DIR / f"{stamp}_original_mono16k.wav",
    )
    clean_out = save_wav(
        result.extracted_audio,
        result.sample_rate,
        UI_OUTPUT_DIR / f"{stamp}_extracted.wav",
    )

    duration_sec = len(result.extracted_audio) / result.sample_rate
    summary = (
        f"**Extraction complete in {result.elapsed_seconds:.2f}s** (CPU)\n\n"
        f"- **Mixture input:** {result.mix_orig_sr} Hz, {result.mix_orig_channels} ch "
        f"-> mono {result.sample_rate} Hz ({duration_sec:.2f}s)\n"
        f"- **Reference input:** {result.ref_orig_sr} Hz, {result.ref_orig_channels} ch "
        f"-> {result.ref_speech_seconds:.2f}s voiced speech used for voiceprint\n"
        f"- **Saved files:** `{orig_out}` and `{clean_out}`"
    )
    return str(orig_out), str(clean_out), summary


def build_app() -> gr.Blocks:
    """Create the Gradio Blocks interface."""
    with gr.Blocks(title="Personalized Background-Voice Suppressor") as demo:
        gr.Markdown(
            "# Personalized Background-Voice Suppressor\n"
            "Record directly from your microphone (or upload WAV/M4A/MP3 files). "
            "Clip 1 builds your voiceprint; Clip 2 is cleaned to keep your voice and suppress background speakers."
        )

        with gr.Row():
            ref_audio = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="1. Your Reference Voice (5–10 s speaking alone)",
            )
            mix_audio = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="2. Mixed Room Recording (you + background voice)",
            )

        with gr.Row():
            vad_checkbox = gr.Checkbox(
                value=True,
                label="Trim silence from reference clip (Silero VAD)",
            )
            norm_checkbox = gr.Checkbox(
                value=True,
                label="Normalize output volume (peak = 0.9)",
            )

        extract_btn = gr.Button("Extract My Voice", variant="primary")

        with gr.Row():
            orig_player = gr.Audio(
                label="Original Mixture (Preprocessed Mono 16 kHz)",
                type="filepath",
                interactive=False,
                buttons=["download"],
            )
            clean_player = gr.Audio(
                label="Cleaned Output (Your Voice Extracted)",
                type="filepath",
                interactive=False,
                buttons=["download"],
            )

        status_md = gr.Markdown("Ready. Record or upload both clips, then click **Extract My Voice**.")

        extract_btn.click(
            fn=run_extraction,
            inputs=[ref_audio, mix_audio, vad_checkbox, norm_checkbox],
            outputs=[orig_player, clean_player, status_md],
        )

        gr.Examples(
            examples=[
                [
                    "samples/wesep_demo/enroll_1.wav",
                    "samples/wesep_demo/mixture.wav",
                    True,
                    True,
                ],
                [
                    "samples/wesep_demo/enroll_2.wav",
                    "samples/wesep_demo/mixture.wav",
                    True,
                    True,
                ],
            ],
            inputs=[ref_audio, mix_audio, vad_checkbox, norm_checkbox],
            label="Quick Test Examples (English 2-speaker demo)",
        )

    return demo


demo = build_app()


if __name__ == "__main__":
    # Preload locally if checkpoint is already on disk; otherwise load lazily so
    # cloud hosts (e.g. Hugging Face Spaces) bind their HTTP port immediately.
    if Path("models/wesep_english/avg_model.pt").exists():
        get_extractor()
    demo.launch(theme=gr.themes.Soft())
