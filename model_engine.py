"""Lightweight LSTM melody generation engine (NumPy inference with PyTorch parity)."""

from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

# Curated preset motifs inspired by the notebook + classical/modern styles
PRESET_MOTIFS: Dict[str, List[int]] = {
    "Ilaiyaraaja / Carnatic Fusion": [60, 62, 64, 65, 67, 69, 71, 72],
    "Classical Piano (C Major)": [60, 64, 67, 72, 71, 67, 64, 60],
    "Melancholic Minor (A Minor)": [57, 60, 64, 65, 64, 60, 59, 57],
    "Ambient Pentatonic": [60, 62, 64, 67, 69, 72, 69, 67],
    "Jazz Bebop": [60, 63, 65, 66, 67, 70, 72, 70],
    "MAESTRO Dataset Excerpt": [],  # Dynamically pulls from real MAESTRO seed bank
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


class MelodyGeneratorEngine:
    """Loads exported LSTM weights and generates pitch sequences autoregressively."""

    def __init__(self, model_dir: str = MODEL_DIR) -> None:
        self.model_dir = model_dir
        vocab_path = os.path.join(model_dir, "vocab.json")
        weights_path = os.path.join(model_dir, "lstm_weights.npz")
        seeds_path = os.path.join(model_dir, "seed_bank.json")

        with open(vocab_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.unique_pitches: List[int] = [int(p) for p in meta["unique_pitches"]]
        self.seq_len: int = int(meta["seq_len"])
        self.hidden_size: int = int(meta["hidden_size"])
        self.num_layers: int = int(meta["num_layers"])

        self.pitch_to_int: Dict[int, int] = {p: i for i, p in enumerate(self.unique_pitches)}
        self.int_to_pitch: Dict[int, int] = {i: p for i, p in enumerate(self.unique_pitches)}
        self.vocab_size = len(self.unique_pitches)

        self.weights = dict(np.load(weights_path))
        self.seed_bank: List[List[int]] = []
        if os.path.exists(seeds_path):
            with open(seeds_path, "r", encoding="utf-8") as f:
                self.seed_bank = json.load(f)

    def snap_to_vocab(self, pitch: int) -> int:
        if pitch in self.pitch_to_int:
            return self.pitch_to_int[pitch]
        nearest = min(self.unique_pitches, key=lambda x: abs(x - pitch))
        return self.pitch_to_int[nearest]

    def predict_next_logits(self, token_seq: List[int]) -> np.ndarray:
        """Run exact 2-layer LSTM forward pass on a single sequence `(seq_len,)`."""
        emb_table = self.weights["embedding.weight"]  # (V, E)
        x = emb_table[np.asarray(token_seq, dtype=np.int64)]  # (T, E)

        for layer in range(self.num_layers):
            w_ih = self.weights[f"lstm.weight_ih_l{layer}"]  # (4H, in_dim)
            w_hh = self.weights[f"lstm.weight_hh_l{layer}"]  # (4H, H)
            b_ih = self.weights[f"lstm.bias_ih_l{layer}"]
            b_hh = self.weights[f"lstm.bias_hh_l{layer}"]
            bias = b_ih + b_hh

            h = np.zeros(self.hidden_size, dtype=np.float32)
            c = np.zeros(self.hidden_size, dtype=np.float32)
            outputs = np.empty((x.shape[0], self.hidden_size), dtype=np.float32)

            # Precompute input projections across all timesteps
            x_proj = x @ w_ih.T + bias  # (T, 4H)
            hs = self.hidden_size
            for t in range(x.shape[0]):
                gates = x_proj[t] + h @ w_hh.T
                i_g = _sigmoid(gates[:hs])
                f_g = _sigmoid(gates[hs : 2 * hs])
                g_g = np.tanh(gates[2 * hs : 3 * hs])
                o_g = _sigmoid(gates[3 * hs :])
                c = f_g * c + i_g * g_g
                h = o_g * np.tanh(c)
                outputs[t] = h
            x = outputs

        last_hidden = x[-1]
        fc1_out = np.maximum(0.0, last_hidden @ self.weights["fc1.weight"].T + self.weights["fc1.bias"])
        logits = fc1_out @ self.weights["fc2.weight"].T + self.weights["fc2.bias"]
        return logits

    def _sample_from_logits(
        self,
        logits: np.ndarray,
        temperature: float = 1.0,
        top_k: int = 12,
        recent_tokens: Optional[List[int]] = None,
        no_repeat_n: int = 3,
    ) -> int:
        # Convert logits to probabilities via stable softmax
        temp = max(float(temperature), 0.1)
        scaled = logits.astype(np.float64) / temp
        scaled -= np.max(scaled)
        probs = np.exp(scaled)
        probs /= np.sum(probs) + 1e-12

        # Penalize immediate repeats as in the original notebook
        if recent_tokens and no_repeat_n > 0:
            for back in range(1, no_repeat_n + 1):
                if len(recent_tokens) >= back:
                    probs[recent_tokens[-back]] *= 0.6

        if top_k is not None and 0 < top_k < len(probs):
            topk_idx = np.argpartition(probs, -top_k)[-top_k:]
            mask = np.ones_like(probs, dtype=bool)
            mask[topk_idx] = False
            probs[mask] = 0.0

        prob_sum = np.sum(probs)
        if prob_sum <= 0:
            return int(np.argmax(logits))
        probs /= prob_sum
        return int(np.random.choice(len(probs), p=probs))

    def build_seed(
        self,
        preset_name: str = "Ilaiyaraaja / Carnatic Fusion",
        custom_motif: Optional[List[int]] = None,
        transpose_semitones: int = 0,
        rng_seed: Optional[int] = None,
    ) -> List[int]:
        """Build a `seq_len` token seed combining dataset context + selected motif."""
        if rng_seed is not None:
            random.seed(rng_seed)
            np.random.seed(rng_seed)

        if self.seed_bank:
            base_pitches = list(random.choice(self.seed_bank))
        else:
            base_pitches = [60, 62, 64, 65, 67, 65, 64, 62] * 7

        seed_tokens = [self.snap_to_vocab(p) for p in base_pitches[-self.seq_len :]]
        if len(seed_tokens) < self.seq_len:
            pad = [seed_tokens[0]] * (self.seq_len - len(seed_tokens))
            seed_tokens = pad + seed_tokens

        motif = custom_motif if custom_motif else PRESET_MOTIFS.get(preset_name, [])
        if motif:
            min_p, max_p = self.unique_pitches[0], self.unique_pitches[-1]
            transposed = [max(min_p, min(max_p, p + transpose_semitones)) for p in motif]
            motif_tokens = [self.snap_to_vocab(p) for p in transposed]
            if len(motif_tokens) < self.seq_len:
                seed_tokens = seed_tokens[: self.seq_len - len(motif_tokens)] + motif_tokens
            else:
                seed_tokens = motif_tokens[-self.seq_len :]
        return seed_tokens

    def generate(
        self,
        length: int = 120,
        temperature: float = 1.0,
        top_k: int = 12,
        no_repeat_n: int = 3,
        preset_name: str = "Ilaiyaraaja / Carnatic Fusion",
        custom_motif: Optional[List[int]] = None,
        transpose_semitones: int = 0,
        include_seed: bool = False,
        rng_seed: Optional[int] = None,
    ) -> List[int]:
        """Generate a sequence of MIDI pitch ints."""
        if rng_seed is not None:
            random.seed(rng_seed)
            np.random.seed(rng_seed)

        seed_tokens = self.build_seed(
            preset_name=preset_name,
            custom_motif=custom_motif,
            transpose_semitones=transpose_semitones,
            rng_seed=rng_seed,
        )
        generated = list(seed_tokens)
        for _ in range(length):
            window = generated[-self.seq_len :]
            logits = self.predict_next_logits(window)
            next_tok = self._sample_from_logits(
                logits,
                temperature=temperature,
                top_k=top_k,
                recent_tokens=generated,
                no_repeat_n=no_repeat_n,
            )
            generated.append(next_tok)

        output_tokens = generated if include_seed else generated[len(seed_tokens) :]
        return [self.int_to_pitch[t] for t in output_tokens]
