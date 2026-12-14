# 🎹 AI Music Generator

An interactive web application for generating melodies with a 2-layer LSTM neural network trained on the **MAESTRO v3.0.0** piano MIDI dataset, paired with a manual MIDI / note-name composer and audio synthesizer.

Developed by **Dakshani, Ranjeetha & Krishna**.

---

## Features

- **AI Melody Studio (LSTM)**:
  - Trained on MAESTRO MIDI piano performances (`C3`–`C6`, 50-note context window).
  - Choose from preset motifs (*Ilaiyaraaja / Carnatic Fusion*, *Classical Piano*, *Melancholic Minor*, *Ambient Pentatonic*, *Jazz Bebop*, *MAESTRO Excerpt*) or enter your own custom seed motif.
  - Tune melody length, temperature (creativity), top-k sampling, transposition, anti-repeat penalty, tempo, and instrument voice.
- **Manual MIDI Composer**:
  - Compose directly using MIDI pitch numbers (e.g. `60, 64, 67, 72`), note names (e.g. `C4, E4, G4, C5`), and rests (`R`).
- **Instant Audio & MIDI Export**:
  - Uses **FluidSynth** with General MIDI SoundFonts in Docker/Linux environments and falls back seamlessly to a pure-Python **Harmonic Synthesizer** anywhere else.
  - Download both `.mid` and `.wav` files directly from the browser.

---

## Project Structure

```text
.
├── app.py                   # Streamlit web application
├── model_engine.py          # Lightweight NumPy LSTM inference engine
├── midi_utils.py            # Pure-Python MIDI parser/writer & WAV synthesis
├── train.py                 # PyTorch LSTM training script (uses maestro-v3.0.0-midi)
├── model/                   # Pre-trained model weights, vocabulary, and seed bank
├── .streamlit/config.toml   # Streamlit server settings
├── Dockerfile               # Container build with FluidSynth + Python runtime
├── render.yaml              # Render Blueprint deployment config
├── railway.toml             # Railway deployment config
├── requirements.txt         # Runtime dependencies (lightweight, <150MB RAM)
└── requirements-train.txt   # Training dependencies (adds PyTorch)
```

---

## Run Locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

### Retrain the LSTM Model (Optional)

Pre-trained model artifacts are already included under `model/`. To retrain from scratch using `maestro-v3.0.0-midi`:

```bash
pip install -r requirements-train.txt
python train.py
```

---

## Deploy to Render

1. Push this repository to **GitHub**.
2. Go to [Render Dashboard](https://dashboard.render.com/) → **New +** → **Blueprint** (or **Web Service**).
3. Connect your GitHub repository.
4. Render automatically detects `render.yaml` and `Dockerfile` (Free plan, Docker runtime, health check `/_stcore/health`).
5. Click **Apply / Deploy** and open your live `.onrender.com` URL.

## Deploy to Railway

1. Push this repository to **GitHub**.
2. Go to [Railway](https://railway.app/) → **New Project** → **Deploy from GitHub repo**.
3. Select this repository — Railway automatically detects `railway.toml` and `Dockerfile`.
4. Under **Settings → Networking**, click **Generate Domain** to get your public `.up.railway.app` URL.
