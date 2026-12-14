"""Train an LSTM melody generation model on the MAESTRO MIDI dataset."""

from __future__ import annotations

import glob
import json
import os
import random
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from midi_utils import parse_midi_notes

# Hyperparameters aligned with the original notebook
DATA_DIR = "maestro-v3.0.0-midi"
MODEL_DIR = "model"
NUM_EXAMPLES = 150
MAX_NOTES_PER_FILE = 256
MIN_PITCH = 48  # C3
MAX_PITCH = 84  # C6
SEQ_LEN = 50
EMBED_DIM = 64
LSTM_UNITS = 128
NUM_LAYERS = 2
BATCH_SIZE = 128
EPOCHS = 8
MAX_TRAIN_SAMPLES = 15000
LEARNING_RATE = 2.5e-3
SEED = 42


class MelodyLSTM(nn.Module):
    """Embedding + stacked LSTM + MLP head for next-pitch prediction."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = EMBED_DIM,
        hidden_size: int = LSTM_UNITS,
        num_layers: int = NUM_LAYERS,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.15 if num_layers > 1 else 0.0,
        )
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        lstm_out, _ = self.lstm(emb)
        last_hidden = lstm_out[:, -1, :]
        h = self.relu(self.fc1(last_hidden))
        return self.fc2(h)


def collect_sequences(data_dir: str) -> List[List[int]]:
    """Scan MIDI files and extract monophonic pitch sequences."""
    midi_paths = sorted(
        set(
            glob.glob(os.path.join(data_dir, "**", "*.midi"), recursive=True)
            + glob.glob(os.path.join(data_dir, "**", "*.mid"), recursive=True)
        )
    )
    if not midi_paths:
        raise FileNotFoundError(
            f"No MIDI files found under '{data_dir}'. Place MAESTRO MIDI files there."
        )

    rng = random.Random(SEED)
    rng.shuffle(midi_paths)
    midi_paths = midi_paths[:NUM_EXAMPLES]

    sequences: List[List[int]] = []
    for path in midi_paths:
        seq = parse_midi_notes(
            path,
            min_pitch=MIN_PITCH,
            max_pitch=MAX_PITCH,
            max_notes=MAX_NOTES_PER_FILE,
        )
        if len(seq) >= SEQ_LEN + 1:
            sequences.append(seq)
    return sequences


def export_numpy_weights(model: MelodyLSTM, out_npz: str) -> None:
    """Export trained PyTorch weights to a compact NumPy archive for fast CPU inference."""
    state: Dict[str, np.ndarray] = {}
    for name, param in model.state_dict().items():
        state[name] = param.detach().cpu().numpy().astype(np.float32)
    np.savez_compressed(out_npz, **state)


def train() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Scanning MIDI files in '{DATA_DIR}'...")
    sequences = collect_sequences(DATA_DIR)
    print(f"Extracted {len(sequences)} valid sequences.")

    flattened = [p for seq in sequences for p in seq]
    unique_pitches = sorted(set(flattened))
    pitch_to_int = {int(p): i for i, p in enumerate(unique_pitches)}
    vocab_size = len(unique_pitches)
    print(f"Vocab size: {vocab_size} pitches ({unique_pitches[0]}..{unique_pitches[-1]})")

    inputs_list: List[List[int]] = []
    targets_list: List[int] = []
    for seq in sequences:
        encoded = [pitch_to_int[p] for p in seq]
        for i in range(len(encoded) - SEQ_LEN):
            inputs_list.append(encoded[i : i + SEQ_LEN])
            targets_list.append(encoded[i + SEQ_LEN])

    inputs = np.array(inputs_list, dtype=np.int64)
    targets = np.array(targets_list, dtype=np.int64)
    if len(inputs) > MAX_TRAIN_SAMPLES:
        idx = np.random.choice(len(inputs), size=MAX_TRAIN_SAMPLES, replace=False)
        inputs = inputs[idx]
        targets = targets[idx]
    print(f"Training samples: {inputs.shape[0]} (seq_len={SEQ_LEN})")

    # Save a compact seed bank of real MAESTRO excerpts for deployment
    seed_bank: List[List[int]] = []
    for seq in sequences[:60]:
        if len(seq) >= SEQ_LEN:
            seed_bank.append([int(p) for p in seq[:SEQ_LEN]])

    dataset = TensorDataset(torch.from_numpy(inputs), torch.from_numpy(targets))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MelodyLSTM(vocab_size=vocab_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        correct = 0
        total = 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            total_loss += loss.item() * bx.size(0)
            correct += (logits.argmax(dim=1) == by).sum().item()
            total += bx.size(0)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} - loss: {total_loss / total:.4f} - acc: {correct / total:.4f}",
            flush=True,
        )

    model.eval()
    pt_path = os.path.join(MODEL_DIR, "music_lstm.pt")
    npz_path = os.path.join(MODEL_DIR, "lstm_weights.npz")
    vocab_path = os.path.join(MODEL_DIR, "vocab.json")
    seeds_path = os.path.join(MODEL_DIR, "seed_bank.json")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "vocab_size": vocab_size,
                "embed_dim": EMBED_DIM,
                "hidden_size": LSTM_UNITS,
                "num_layers": NUM_LAYERS,
                "seq_len": SEQ_LEN,
            },
        },
        pt_path,
    )
    export_numpy_weights(model, npz_path)

    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "unique_pitches": unique_pitches,
                "seq_len": SEQ_LEN,
                "embed_dim": EMBED_DIM,
                "hidden_size": LSTM_UNITS,
                "num_layers": NUM_LAYERS,
            },
            f,
            indent=2,
        )

    with open(seeds_path, "w", encoding="utf-8") as f:
        json.dump(seed_bank, f)

    print(f"Saved model artifacts to '{MODEL_DIR}/' successfully.")


if __name__ == "__main__":
    train()
