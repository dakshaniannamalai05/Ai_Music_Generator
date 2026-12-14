"""Streamlit Web Application for the AI Music Generator (MAESTRO LSTM + MIDI Composer)."""

from __future__ import annotations

import os
import re
import tempfile
from typing import List, Optional, Tuple

import numpy as np
import streamlit as st

from midi_utils import (
    INSTRUMENT_MIDI_PROGRAMS,
    find_soundfont,
    pitch_to_note_name,
    render_melody,
)
from model_engine import MODEL_DIR, PRESET_MOTIFS, MelodyGeneratorEngine

st.set_page_config(
    page_title="AI Music Generator",
    page_icon="🎹",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle, theme-safe styling
st.markdown(
    """
    <style>
    .hero-card {
        padding: 1.5rem 1.75rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(79, 70, 229, 0.16), rgba(14, 165, 233, 0.14));
        border: 1px solid rgba(128, 128, 128, 0.25);
        margin-bottom: 1.25rem;
    }
    .hero-card h1 {
        margin: 0 0 0.35rem 0;
        font-size: 2rem;
    }
    .hero-card p {
        margin: 0;
        opacity: 0.88;
        font-size: 1rem;
    }
    .note-strip {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.85rem;
        padding: 0.75rem 1rem;
        border-radius: 10px;
        background: rgba(128, 128, 128, 0.10);
        border: 1px solid rgba(128, 128, 128, 0.2);
        overflow-x: auto;
        white-space: nowrap;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

NOTE_NAME_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
NOTE_BASE_SEMITONES = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}


@st.cache_resource(show_spinner="Loading trained MAESTRO LSTM model...")
def load_engine() -> MelodyGeneratorEngine:
    return MelodyGeneratorEngine(MODEL_DIR)


def parse_note_tokens(raw_text: str) -> Tuple[List[int], List[str]]:
    """Parse comma/space-separated MIDI numbers (e.g. 60) or note names (e.g. C4, F#4, R)."""
    pitches: List[int] = []
    invalid: List[str] = []
    tokens = [t.strip() for t in re.split(r"[,\s]+", raw_text.strip()) if t.strip()]

    for tok in tokens:
        if tok.upper() in ("R", "REST", "-"):
            pitches.append(0)
            continue
        if re.fullmatch(r"-?\d+", tok):
            val = int(tok)
            if 0 <= val <= 127:
                pitches.append(val)
            else:
                invalid.append(tok)
            continue
        match = NOTE_NAME_RE.match(tok)
        if match:
            letter, accidental, octave_str = match.groups()
            semitone = NOTE_BASE_SEMITONES[letter.upper()]
            if accidental == "#":
                semitone += 1
            elif accidental == "b":
                semitone -= 1
            midi_num = (int(octave_str) + 1) * 12 + semitone
            if 0 <= midi_num <= 127:
                pitches.append(midi_num)
            else:
                invalid.append(tok)
        else:
            invalid.append(tok)
    return pitches, invalid


def synthesize_to_bytes(
    pitches: List[int],
    seconds_per_note: float,
    instrument: str,
    prefer_fluidsynth: bool,
) -> Tuple[bytes, bytes, str]:
    """Render pitches to in-memory MIDI and WAV bytes using a temporary directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        midi_path = os.path.join(tmpdir, "composition.mid")
        wav_path = os.path.join(tmpdir, "composition.wav")
        midi_out, wav_out, engine_name = render_melody(
            pitches=pitches,
            midi_path=midi_path,
            wav_path=wav_path,
            seconds_per_note=seconds_per_note,
            instrument=instrument,
            prefer_fluidsynth=prefer_fluidsynth,
        )
        with open(midi_out, "rb") as fm:
            midi_bytes = fm.read()
        with open(wav_out, "rb") as fw:
            wav_bytes = fw.read()
    return midi_bytes, wav_bytes, engine_name


def render_result_panel(
    state_key: str,
    filename_prefix: str,
) -> None:
    """Display generated audio player, downloads, stats, and pitch contour."""
    result = st.session_state.get(state_key)
    if not result:
        return

    pitches: List[int] = result["pitches"]
    midi_bytes: bytes = result["midi_bytes"]
    wav_bytes: bytes = result["wav_bytes"]
    engine_name: str = result["engine_name"]
    seconds_per_note: float = result["seconds_per_note"]
    instrument: str = result["instrument"]

    active_pitches = [p for p in pitches if p > 0]
    total_duration = len(pitches) * seconds_per_note

    st.success(f"Generated {len(pitches)} notes ({total_duration:.1f}s) using **{instrument}** via **{engine_name}**.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Notes", len(pitches))
    c2.metric("Duration", f"{total_duration:.1f} s")
    if active_pitches:
        c3.metric("Lowest Note", f"{pitch_to_note_name(min(active_pitches))} ({min(active_pitches)})")
        c4.metric("Highest Note", f"{pitch_to_note_name(max(active_pitches))} ({max(active_pitches)})")
    else:
        c3.metric("Lowest Note", "—")
        c4.metric("Highest Note", "—")

    st.audio(wav_bytes, format="audio/wav")

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="⬇️ Download MIDI (.mid)",
            data=midi_bytes,
            file_name=f"{filename_prefix}.mid",
            mime="audio/midi",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="⬇️ Download Audio (.wav)",
            data=wav_bytes,
            file_name=f"{filename_prefix}.wav",
            mime="audio/wav",
            use_container_width=True,
        )

    st.markdown("**Melody Pitch Contour (MIDI Pitch over Step)**")
    chart_data = np.array([p if p > 0 else np.nan for p in pitches], dtype=float)
    st.line_chart(chart_data, height=220)

    preview_tokens = [
        f"{pitch_to_note_name(p)}({p})" if p > 0 else "REST"
        for p in pitches[:48]
    ]
    suffix = " ..." if len(pitches) > 48 else ""
    st.markdown(
        f"<div class='note-strip'>{' · '.join(preview_tokens)}{suffix}</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    engine: Optional[MelodyGeneratorEngine] = None
    model_error: Optional[str] = None
    try:
        engine = load_engine()
    except Exception as exc:
        model_error = str(exc)

    has_fluidsynth = find_soundfont() is not None

    with st.sidebar:
        st.header("🎛️ Studio Status")
        if engine is not None:
            st.success("MAESTRO LSTM Model: Loaded")
            st.caption(
                f"Vocabulary: **{engine.vocab_size}** pitches "
                f"({pitch_to_note_name(engine.unique_pitches[0])}–{pitch_to_note_name(engine.unique_pitches[-1])})  \n"
                f"Context window: **{engine.seq_len}** notes  \n"
                f"Seed bank: **{len(engine.seed_bank)}** MAESTRO excerpts"
            )
        else:
            st.error(f"Model unavailable: {model_error}")

        st.divider()
        prefer_fluidsynth = st.toggle(
            "Use FluidSynth SoundFont (when available)",
            value=has_fluidsynth,
            disabled=not has_fluidsynth,
            help="FluidSynth is enabled automatically in Docker/cloud containers with General MIDI soundfonts; Harmonic Synth runs everywhere.",
        )
        st.caption(
            "Audio Engine: "
            + ("FluidSynth GM + Harmonic Synth fallback" if has_fluidsynth else "Pure-Python Harmonic Synth")
        )
        st.divider()
        st.caption("Developed by Dakshani, Ranjeetha & Krishna")

    st.markdown(
        """
        <div class="hero-card">
            <h1>🎹 AI Music Generator</h1>
            <p>Generate original melodies with a 2-layer LSTM neural network trained on the MAESTRO piano dataset, or compose custom sequences from MIDI numbers &amp; note names.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_ai, tab_manual = st.tabs(["🤖 AI Melody Studio (LSTM)", "🎼 Manual MIDI Composer"])

    with tab_ai:
        if engine is None:
            st.error(
                "Trained model artifacts were not found in `model/`. Run `python train.py` to generate them."
            )
        else:
            col_left, col_right = st.columns([1.2, 1.0], gap="large")
            with col_left:
                preset_options = list(PRESET_MOTIFS.keys()) + ["Custom Seed Motif"]
                preset_choice = st.selectbox(
                    "🎭 Style / Seed Motif",
                    preset_options,
                    index=0,
                    help="The seed motif primes the LSTM before generating new notes.",
                )

                custom_motif_pitches: Optional[List[int]] = None
                if preset_choice == "Custom Seed Motif":
                    raw_seed = st.text_input(
                        "Enter custom seed motif (MIDI numbers or note names)",
                        value="60, 62, 64, 65, 67, 69, 71, 72",
                    )
                    parsed_seed, bad_seed = parse_note_tokens(raw_seed)
                    if bad_seed:
                        st.warning(f"Ignored invalid seed tokens: {', '.join(bad_seed)}")
                    custom_motif_pitches = parsed_seed

                instrument_ai = st.selectbox(
                    "🎻 Instrument Voice",
                    list(INSTRUMENT_MIDI_PROGRAMS.keys()),
                    index=0,
                    key="ai_instrument",
                )

                include_seed = st.checkbox(
                    "Include seed context notes at the start of playback",
                    value=False,
                )

            with col_right:
                length = st.slider("📏 Melody Length (notes)", 24, 240, 80, step=8)
                seconds_per_note = st.slider(
                    "⏱️ Note Duration (seconds / note)", 0.15, 0.90, 0.32, step=0.02
                )
                temperature = st.slider(
                    "🔥 Creativity (Temperature)",
                    0.4,
                    1.6,
                    1.0,
                    step=0.05,
                    help="Lower = more structured & predictable; higher = more adventurous.",
                )
                c_a, c_b, c_c = st.columns(3)
                with c_a:
                    top_k = st.number_input("Top-K", min_value=2, max_value=engine.vocab_size, value=12)
                with c_b:
                    transpose = st.number_input("Transpose", min_value=-12, max_value=12, value=0)
                with c_c:
                    no_repeat_n = st.number_input("Anti-Repeat", min_value=0, max_value=6, value=3)

            if st.button("🎵 Generate AI Melody", type="primary", use_container_width=True):
                with st.spinner("Composing melody with LSTM and synthesizing audio..."):
                    pitches = engine.generate(
                        length=int(length),
                        temperature=float(temperature),
                        top_k=int(top_k),
                        no_repeat_n=int(no_repeat_n),
                        preset_name=preset_choice,
                        custom_motif=custom_motif_pitches,
                        transpose_semitones=int(transpose),
                        include_seed=include_seed,
                    )
                    midi_bytes, wav_bytes, engine_name = synthesize_to_bytes(
                        pitches=pitches,
                        seconds_per_note=float(seconds_per_note),
                        instrument=instrument_ai,
                        prefer_fluidsynth=prefer_fluidsynth,
                    )
                    st.session_state["ai_result"] = {
                        "pitches": pitches,
                        "midi_bytes": midi_bytes,
                        "wav_bytes": wav_bytes,
                        "engine_name": engine_name,
                        "seconds_per_note": float(seconds_per_note),
                        "instrument": instrument_ai,
                    }

            render_result_panel("ai_result", "ai_melody")

    with tab_manual:
        st.info(
            "Enter **MIDI pitch numbers** (e.g., `60, 64, 67, 72`) or **note names** "
            "(e.g., `C4, E4, G4, C5`), separated by commas or spaces. Use `R` for a rest."
        )

        quick_examples = {
            "Twinkle Twinkle": "60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60",
            "C Major Arpeggio": "C4, E4, G4, C5, G4, E4, C4",
            "Für Elise Motif": "E5, D#5, E5, D#5, E5, B4, D5, C5, A4",
            "Carnatic Mayamalavagowla": "60, 61, 65, 67, 68, 72, 68, 67, 65, 61, 60",
        }
        selected_example = st.selectbox(
            "📝 Load Example Sequence (optional)",
            ["Custom"] + list(quick_examples.keys()),
        )
        default_notes = (
            quick_examples[selected_example]
            if selected_example != "Custom"
            else "60, 60, 67, 67, 69, 69, 67"
        )

        user_notes_raw = st.text_area(
            "🎹 Your Melody Sequence",
            value=default_notes,
            height=100,
        )

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            manual_duration = st.slider(
                "🎚️ Note Duration (seconds / note)", 0.15, 2.0, 0.45, step=0.05, key="manual_dur"
            )
        with m_col2:
            manual_instrument = st.selectbox(
                "🎻 Instrument Voice",
                list(INSTRUMENT_MIDI_PROGRAMS.keys()),
                index=0,
                key="manual_instrument",
            )

        if st.button("🎶 Synthesize & Play", type="primary", use_container_width=True):
            parsed, invalid = parse_note_tokens(user_notes_raw)
            if invalid:
                st.warning(f"Skipped unrecognized tokens: {', '.join(invalid)}")
            if not parsed:
                st.error("Please enter at least one valid MIDI number (0–127) or note name (e.g., C4).")
            else:
                with st.spinner("Synthesizing your melody..."):
                    midi_bytes, wav_bytes, engine_name = synthesize_to_bytes(
                        pitches=parsed,
                        seconds_per_note=float(manual_duration),
                        instrument=manual_instrument,
                        prefer_fluidsynth=prefer_fluidsynth,
                    )
                    st.session_state["manual_result"] = {
                        "pitches": parsed,
                        "midi_bytes": midi_bytes,
                        "wav_bytes": wav_bytes,
                        "engine_name": engine_name,
                        "seconds_per_note": float(manual_duration),
                        "instrument": manual_instrument,
                    }

        render_result_panel("manual_result", "custom_melody")


if __name__ == "__main__":
    main()
