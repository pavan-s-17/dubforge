# DubForge

**100% Free (₹0), Local-First, Unlimited-Length AI Video Translation, Voice Cloning, and Visual Lip-Sync Studio for Windows.**

DubForge is designed to dub long-form videos—including 2–3 hour films, lectures, podcasts, and technical talks—completely locally on consumer Windows hardware without paid APIs, cloud lock-in, watermarks, or browser upload limits.

---

## Core Architectural Guarantees

1. **Zero Cost (₹0) & Commercial-Safe Stack**
   - Every dependency and model target uses permissive open licenses (`MIT`, `Apache-2.0`, `BSD`, `LGPL`).
   - Native 4K pass-through (`ffmpeg -c:v copy`) preserves non-speaking frames untouched with zero quality loss.
2. **Dialogue-Only Replacement (Never Touch Songs, BGM, or Fight SFX)**
   - **Gate 1 — Clean-Speech Auto-Bypass:** Detects clean lectures/podcasts and skips heavy stem separation for 3x–5x CPU speedup.
   - **Gate 2 — 3-Stem Separation:** Isolates `Dialogue`, `Music/Songs`, and `Effects/Foley` via ONNX Runtime (`RoFormer` / `MDX-Net` when weights are present, with energy-preserving STFT Mid-Side + HPSS Wiener fallback).
   - **Gate 3 — Singing & Event Locking:** Runs `Silero VAD` + `YAMNet` audio event classification on the dialogue stem so singing verses, chants, background scores, and fight/action SFX are strictly locked (`skip_dub = True`) and kept untouched.
3. **Progressive Scene-Aware Chunking & Crash-Proof Resume**
   - Splits unlimited-length source videos losslessly (`-c:v copy`) at keyframes aligned with `PySceneDetect` scene cuts and `Silero VAD` silence gaps into 2–5 minute chunks.
   - Persists job, chunk, speaker, and segment checkpoints in SQLite (`WAL` mode) so interrupted runs resume instantly and Part 1 can stream/preview while later chunks process.
4. **CPU 3x–5x Acceleration & Global Voice Consistency**
   - Targets `CTranslate2` (`int8`), `faster-whisper` (`int8`), and `ONNX Runtime` over raw PyTorch eager execution.
   - Builds a global `speakers.json` bank with the cleanest 8-second solo reference WAV per speaker (`ref_SPEAKER_00.wav`, etc.) before chunk rendering starts so cloned voices never drift across chunks.

---

## ₹0 Commercial-Safe Stack Summary

| Layer | Technology / Model Target | License | Runtime |
| --- | --- | --- | --- |
| Desktop Shell | Tauri v2 (Rust) + Native File Dialog | MIT / Apache-2.0 | Native Windows |
| Studio UI | React 19 + TypeScript + Vite + Tailwind CSS v4 + shadcn/ui | MIT | Web / WebView2 |
| Sidecar API & State | Python 3.11+ FastAPI + SQLite (WAL) | MIT / Public Domain | Local CPU |
| Video Chunking & Mux | FFmpeg / FFprobe (`-c:v copy`) + PySceneDetect | LGPL / BSD | Native C / Python |
| 3-Gate Audio Filter | ONNX Runtime (`RoFormer`/`MDX-Net`, `Silero VAD`, `YAMNet`) + SciPy DSP | MIT / Apache-2.0 | ONNX CPU / CUDA |
| Translation *(M2)* | CTranslate2 `int8` (`IndicTrans2-200M` / `Qwen-2.5`) | MIT / Apache-2.0 | C++ (`int8`) |
| Voice Cloning *(M3)* | `Qwen3-TTS-0.6B` / `Kokoro-82M` ONNX + FFmpeg `atempo` | Apache-2.0 | ONNX / CPU |
| Lip-Sync *(M4)* | `MediaPipe FaceMesh` + `BiSeNet` + `MuseTalk 1.5` / `LatentSync 1.6` | Apache-2.0 / MIT | Local / Optional T4 |

---

## Repository Structure

```text
DubForge/
├── engine/                     # Python 3.11+ FastAPI AI sidecar
│   ├── config.py               # Runtime settings & model paths
│   ├── main.py                 # FastAPI REST + WebSocket server
│   ├── requirements.txt        # CPU-first + optional CUDA notes
│   ├── db/
│   │   └── database.py         # SQLite (WAL mode) schema & checkpoint manager
│   └── core/
│       ├── chunker.py          # Keyframe + scene + silence lossless splitter/concat
│       ├── stem_separator.py   # 3-Gate audio filter (bypass, 3-stem, VAD+YAMNet lock)
│       ├── speaker_bank.py     # Global speaker clustering + 8s solo ref WAV extractor
│       ├── translator.py       # CTranslate2 isochronous translation interface (M2)
│       ├── voice_cloner.py     # ONNX TTS + atempo + sidechain ducking interface (M3)
│       └── lipsync_compositor.py # FaceMesh gating + 4K Laplacian blend interface (M4)
├── frontend/                   # React 19 + Vite + Tailwind v4 + shadcn/ui dark studio
├── src-tauri/                  # Tauri v2 desktop shell (com.pavans.dubforge)
├── models/                     # Local ONNX/CTranslate2 weights directory (gitignored)
└── scripts/
    └── verify_milestone1.py    # End-to-end Milestone 1 synthetic video verification
```

---

## Quick Start (Windows PowerShell)

### Prerequisites
- **Python 3.11+**
- **FFmpeg & FFprobe** on `PATH` (`ffmpeg -version`)
- **Node.js 20+** (for `frontend/`)
- **Rust / Cargo** (for `src-tauri/` desktop builds)

### 1. Python Sidecar Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r engine/requirements.txt
```

### 2. Verify Milestone 1 End-to-End
Generates a synthetic 45-second video containing spoken dialogue, stereo background music, action SFX, and a simulated singing section, runs `chunker.py`, `stem_separator.py`, and `speaker_bank.py`, and verifies SQLite WAL persistence and lock isolation:
```powershell
python scripts/verify_milestone1.py
```

### 3. Start the Local Sidecar & Studio UI
```powershell
# Terminal 1: FastAPI AI Sidecar (http://127.0.0.1:8420)
python -m uvicorn engine.main:app --host 127.0.0.1 --port 8420

# Terminal 2: React Studio Frontend (http://localhost:5173)
cd frontend
npm install
npm run dev
```

### 4. Run as Native Windows Desktop App (Tauri v2)
```powershell
cargo tauri dev
```

---

## Milestone Roadmap

- **Milestone 1 (Current):** Monorepo scaffold, SQLite WAL persistence & resume, lossless scene-aware video chunker, 3-Gate dialogue-only stem separator, global speaker bank extractor, FastAPI sidecar, Tauri v2 + React dark studio shell.
- **Milestone 2:** `faster-whisper` `int8` ASR + `CTranslate2` (`IndicTrans2-200M` / `Qwen-2.5`) isochronous syllable-budgeted translation.
- **Milestone 3:** `Qwen3-TTS-0.6B` / `Kokoro-82M` ONNX zero-shot voice cloning, `FFmpeg atempo` (`0.88x–1.12x`) sync, and sidechain-ducked 3-stem audio mastering.
- **Milestone 4:** `MediaPipe FaceMesh` active-speaker gating, `BiSeNet` jawline blending, `MuseTalk 1.5` / `LatentSync 1.6` lip-sync, and optional free Colab/Kaggle T4 remote worker bridge.
- **Milestone 5:** Live waveform scrubbing, segment re-dubbing, and packaged Windows `.msi` / `.exe` installer.
