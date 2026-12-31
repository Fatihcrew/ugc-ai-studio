#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 -m venv .venv
p=.venv/bin/python
$p -m pip install -r requirements.txt
if [[ ${1:-} == gpu ]]; then
  $p -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
  $p -m pip install -r requirements-gpu.in
  $p -c 'from diffusers import LTXImageToVideoPipeline; import torch; print(torch.cuda.get_device_properties(0))'
fi
$p -m pip check
$p -c 'import flask, PIL.Image'
ffprobe -version | head -1
ffmpeg -v error -f lavfi -i 'flite=text=Ready:voice=slt' -frames:a 1 -f null - || command -v espeak
