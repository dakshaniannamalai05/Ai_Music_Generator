"""Pure-Python MIDI parsing, MIDI writing, and audio synthesis utilities."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
from typing import Iterable, List, Optional

import numpy as np
from scipy.io import wavfile

# Common SoundFont locations on Linux (Render / Railway Docker images)
DEFAULT_SOUNDFONT_PATHS = [
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/default-GM.sf2",
    "/usr/share/soundfonts/FluidR3_GM.sf2",
    "GeneralUser.sf2",
]

INSTRUMENT_MIDI_PROGRAMS = {
    "Grand Piano": 0,
    "Electric Piano": 4,
    "Acoustic Guitar": 24,
    "String Ensemble": 48,
    "Flute": 73,
}


def _read_vlq(data: bytes, pos: int) -> tuple[int, int]:
    """Read a MIDI variable-length quantity starting at `pos`."""
    value = 0
    while pos < len(data):
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not (byte & 0x80):
            break
    return value, pos


def _to_vlq(value: int) -> bytes:
    """Encode a non-negative integer as a MIDI variable-length quantity."""
    buf = [value & 0x7F]
    value >>= 7
    while value > 0:
        buf.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(buf))


def parse_midi_notes(
    midi_path: str,
    min_pitch: int = 48,
    max_pitch: int = 84,
    max_notes: int = 256,
) -> List[int]:
    """Parse a Standard MIDI File and return a monophonic pitch sequence.

    Mirrors the notebook's `midi_to_monophonic_notes` behavior without requiring
    `pretty_midi` or `music21`: notes are sorted by onset tick, filtered to
    `[min_pitch, max_pitch]`, immediate pitch repeats are collapsed, and the
    result is truncated to `max_notes`.
    """
    try:
        with open(midi_path, "rb") as f:
            raw = f.read()
    except OSError:
        return []

    if len(raw) < 14 or raw[:4] != b"MThd":
        return []

    header_len = struct.unpack(">I", raw[4:8])[0]
    if header_len < 6 or len(raw) < 8 + header_len:
        return []

    _fmt, num_tracks, _division = struct.unpack(">HHH", raw[8:14])
    pos = 8 + header_len
    events: List[tuple[int, int]] = []

    for _ in range(num_tracks):
        if pos + 8 > len(raw) or raw[pos : pos + 4] != b"MTrk":
            break
        track_len = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
        track_start = pos + 8
        track_end = min(len(raw), track_start + track_len)
        t_pos = track_start
        abs_tick = 0
        running_status = 0

        while t_pos < track_end:
            delta, t_pos = _read_vlq(raw, t_pos)
            abs_tick += delta
            if t_pos >= track_end:
                break

            status = raw[t_pos]
            if status < 0x80:
                if running_status == 0:
                    break
                status = running_status
            else:
                t_pos += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:
                if t_pos >= track_end:
                    break
                _meta_type = raw[t_pos]
                t_pos += 1
                meta_len, t_pos = _read_vlq(raw, t_pos)
                t_pos += meta_len
            elif status in (0xF0, 0xF7):
                sysex_len, t_pos = _read_vlq(raw, t_pos)
                t_pos += sysex_len
            else:
                msg_type = status & 0xF0
                if msg_type in (0xC0, 0xD0):
                    t_pos += 1
                elif msg_type in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                    if t_pos + 1 >= track_end:
                        break
                    d1 = raw[t_pos]
                    d2 = raw[t_pos + 1]
                    t_pos += 2
                    if msg_type == 0x90 and d2 > 0 and (status & 0x0F) != 9:
                        events.append((abs_tick, d1))
                else:
                    break

        pos = track_end

    if not events:
        return []

    events.sort(key=lambda x: x[0])
    pitches: List[int] = []
    last_pitch: Optional[int] = None
    for _tick, pitch in events:
        if pitch < min_pitch or pitch > max_pitch:
            continue
        if last_pitch is None or pitch != last_pitch:
            pitches.append(int(pitch))
            last_pitch = pitch
        if len(pitches) >= max_notes:
            break
    return pitches


def write_midi_file(
    pitches: Iterable[int],
    out_path: str,
    seconds_per_note: float = 0.4,
    tempo_bpm: int = 120,
    program: int = 0,
    velocity: int = 100,
) -> str:
    """Write a standard Type-0 MIDI file from a sequence of MIDI pitch ints."""
    ticks_per_quarter = 480
    us_per_quarter = int(60_000_000 / max(20, tempo_bpm))
    seconds_per_quarter = 60.0 / max(20, tempo_bpm)
    note_ticks = max(60, int((seconds_per_note / seconds_per_quarter) * ticks_per_quarter))

    track_bytes = bytearray()

    # Tempo meta event
    track_bytes.extend(_to_vlq(0))
    track_bytes.extend(bytes([0xFF, 0x51, 0x03]))
    track_bytes.extend(us_per_quarter.to_bytes(3, byteorder="big"))

    # Program change (instrument) on channel 0
    track_bytes.extend(_to_vlq(0))
    track_bytes.extend(bytes([0xC0, max(0, min(127, int(program)))]))

    vel = max(1, min(127, int(velocity)))
    pending_rest_ticks = 0

    for raw_pitch in pitches:
        p = int(raw_pitch)
        if p <= 0:
            pending_rest_ticks += note_ticks
            continue
        p = max(0, min(127, p))
        track_bytes.extend(_to_vlq(pending_rest_ticks))
        pending_rest_ticks = 0
        track_bytes.extend(bytes([0x90, p, vel]))
        track_bytes.extend(_to_vlq(note_ticks))
        track_bytes.extend(bytes([0x80, p, 0]))

    track_bytes.extend(_to_vlq(pending_rest_ticks))
    track_bytes.extend(bytes([0xFF, 0x2F, 0x00]))

    header = struct.pack(">4sIHHH", b"MThd", 6, 0, 1, ticks_per_quarter)
    track_chunk = struct.pack(">4sI", b"MTrk", len(track_bytes)) + track_bytes

    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header + track_chunk)
    return out_path


def find_soundfont() -> Optional[str]:
    """Return the first available General MIDI soundfont path, if any."""
    for path in DEFAULT_SOUNDFONT_PATHS:
        if os.path.exists(path):
            return path
    return None


def midi_to_wav_fluidsynth(
    midi_path: str,
    wav_path: str,
    soundfont_path: Optional[str] = None,
    sample_rate: int = 44100,
) -> Optional[str]:
    """Render MIDI to WAV using FluidSynth if installed and soundfont exists."""
    if not shutil.which("fluidsynth"):
        return None
    sf = soundfont_path or find_soundfont()
    if not sf or not os.path.exists(sf):
        return None
    cmd = ["fluidsynth", "-ni", sf, midi_path, "-F", wav_path, "-r", str(sample_rate)]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return wav_path if os.path.exists(wav_path) else None
    except subprocess.CalledProcessError:
        return None


def _midi_pitch_to_freq(pitch: int) -> float:
    return 440.0 * (2.0 ** ((pitch - 69) / 12.0))


def synthesize_melody_wav(
    pitches: Iterable[int],
    wav_path: str,
    seconds_per_note: float = 0.35,
    instrument: str = "Grand Piano",
    sample_rate: int = 44100,
) -> Optional[str]:
    """Synthesize a warm polyphonic-tail WAV file directly using NumPy/SciPy."""
    pitch_list = [int(p) for p in pitches]
    if not pitch_list:
        return None

    note_dur = max(0.08, float(seconds_per_note))
    tail_dur = 0.25
    total_dur = len(pitch_list) * note_dur + tail_dur + 0.1
    total_samples = int(sample_rate * total_dur)
    mix_buffer = np.zeros(total_samples, dtype=np.float64)

    for idx, pitch in enumerate(pitch_list):
        if pitch <= 0:
            continue
        start_sample = int(idx * note_dur * sample_rate)
        dur = note_dur + tail_dur
        n_samples = int(dur * sample_rate)
        if start_sample + n_samples > total_samples:
            n_samples = total_samples - start_sample
        if n_samples <= 0:
            continue

        t = np.linspace(0.0, n_samples / sample_rate, n_samples, endpoint=False)
        freq = _midi_pitch_to_freq(pitch)

        if instrument == "Electric Piano":
            wave = (
                0.65 * np.sin(2 * np.pi * freq * t)
                + 0.22 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-6.0 * t)
                + 0.13 * np.sin(2 * np.pi * 4 * freq * t) * np.exp(-12.0 * t)
            )
            decay_rate = 3.2
        elif instrument == "Acoustic Guitar":
            wave = (
                0.55 * np.sin(2 * np.pi * freq * t)
                + 0.25 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-4.5 * t)
                + 0.15 * np.sin(2 * np.pi * 3 * freq * t) * np.exp(-7.0 * t)
                + 0.05 * np.sin(2 * np.pi * 5 * freq * t) * np.exp(-10.0 * t)
            )
            decay_rate = 4.5
        elif instrument == "String Ensemble":
            wave = (
                0.45 * np.sin(2 * np.pi * freq * t)
                + 0.25 * np.sin(2 * np.pi * (freq * 1.003) * t)
                + 0.20 * np.sin(2 * np.pi * (freq * 0.997) * t)
                + 0.10 * np.sin(2 * np.pi * 2 * freq * t)
            )
            decay_rate = 1.1
        elif instrument == "Flute":
            vibrato = 1.0 + 0.004 * np.sin(2 * np.pi * 5.2 * t)
            wave = (
                0.78 * np.sin(2 * np.pi * freq * vibrato * t)
                + 0.16 * np.sin(2 * np.pi * 2 * freq * vibrato * t)
                + 0.06 * np.sin(2 * np.pi * 3 * freq * vibrato * t)
            )
            decay_rate = 1.4
        else:
            wave = (
                0.58 * np.sin(2 * np.pi * freq * t)
                + 0.24 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-2.5 * t)
                + 0.12 * np.sin(2 * np.pi * 3 * freq * t) * np.exp(-4.5 * t)
                + 0.06 * np.sin(2 * np.pi * 4 * freq * t) * np.exp(-7.0 * t)
            )
            decay_rate = 2.8

        attack_time = 0.05 if instrument in ("String Ensemble", "Flute") else 0.012
        attack_len = min(int(sample_rate * attack_time), max(1, n_samples // 4))
        release_len = min(int(sample_rate * 0.08), max(1, n_samples // 4))

        envelope = np.exp(-decay_rate * t)
        envelope[:attack_len] *= np.linspace(0.0, 1.0, attack_len)
        envelope[-release_len:] *= np.linspace(1.0, 0.0, release_len)

        mix_buffer[start_sample : start_sample + n_samples] += wave * envelope

    max_amp = np.max(np.abs(mix_buffer))
    if max_amp > 0:
        mix_buffer = (mix_buffer / max_amp) * 0.92

    pcm16 = (mix_buffer * 32767).astype(np.int16)
    parent = os.path.dirname(wav_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    wavfile.write(wav_path, sample_rate, pcm16)
    return wav_path


def render_melody(
    pitches: Iterable[int],
    midi_path: str,
    wav_path: str,
    seconds_per_note: float = 0.35,
    instrument: str = "Grand Piano",
    prefer_fluidsynth: bool = True,
) -> tuple[str, str, str]:
    """Write MIDI and render WAV (using FluidSynth if available, else Python synth).

    Returns `(midi_path, wav_path, engine_used)`.
    """
    pitch_list = [int(p) for p in pitches]
    program = INSTRUMENT_MIDI_PROGRAMS.get(instrument, 0)
    tempo_bpm = max(40, min(220, int(round(60.0 / max(0.1, seconds_per_note)))))
    write_midi_file(
        pitch_list,
        midi_path,
        seconds_per_note=seconds_per_note,
        tempo_bpm=tempo_bpm,
        program=program,
    )

    if prefer_fluidsynth:
        fs_out = midi_to_wav_fluidsynth(midi_path, wav_path)
        if fs_out:
            return midi_path, fs_out, "FluidSynth (General MIDI)"

    synthesize_melody_wav(
        pitch_list,
        wav_path,
        seconds_per_note=seconds_per_note,
        instrument=instrument,
    )
    return midi_path, wav_path, "Harmonic Synth"


def pitch_to_note_name(pitch: int) -> str:
    """Convert a MIDI pitch number (0-127) to scientific pitch notation (e.g. 60 -> C4)."""
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    octave = (pitch // 12) - 1
    return f"{names[pitch % 12]}{octave}"
