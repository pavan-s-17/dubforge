# Local AI Model Weights Directory

Downloaded model weights are excluded from Git via `.gitignore` (`*.onnx`, `*.bin`, `*.safetensors`).

Place permissive-license local models here for accelerated ONNX/C++ execution:
- `silero_vad.onnx` (MIT) — Gate 3 Voice Activity Detection
- `yamnet.onnx` (Apache-2.0) — Gate 3 Singing / Music / SFX event lock classifier
- `mdx_net_vocals.onnx` or `roformer_vocals.onnx` (MIT) — Gate 2 Stem Separator
- `wespeaker.onnx` (Apache-2.0) — Global Speaker Bank embedding extractor

When optional `.onnx` model files are not yet downloaded, DubForge's Milestone 1 pipeline automatically uses its deterministic SciPy/FFmpeg DSP backend so local testing and verification work out-of-the-box at ₹0 cost.
