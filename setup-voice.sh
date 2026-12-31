#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 -m venv .voice
.voice/bin/python -m pip install piper-tts==1.3.0 requests
.voice/bin/python -m pip check
cd .voice
curl -fsSL https://github.com/rhasspy/piper/releases/download/v0.0.2/voice-en-us-lessac-medium.tar.gz -o voice.tar.gz
echo "d45ca50084c0558eb9581cd7d26938043bc8853513da47c63b94d95a2367a5c9  voice.tar.gz" | sha256sum -c -
tar xzf voice.tar.gz en-us-lessac-medium.onnx en-us-lessac-medium.onnx.json MODEL_CARD
echo 'Testing the voice.' | bin/piper -m en-us-lessac-medium.onnx -f check.wav
ffprobe -v error -show_entries stream=sample_rate check.wav
touch ready
