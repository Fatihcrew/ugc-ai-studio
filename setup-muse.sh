#!/bin/bash
# Optional, separate Python stack for upstream MMDetection and MMPose.
set -eu
cd "$(dirname "$0")"
p="$PWD/.muse/bin/python"
home="$PWD/.muse/src"
.venv/bin/python -m pip install uv
.venv/bin/uv venv --allow-existing --seed --python 3.10 .muse
if [ ! -d "$home/.git" ]; then
  git clone https://github.com/TMElyralab/MuseTalk.git "$home"
fi
cd "$home"
git checkout 69963839c0cdb66f63a6530c98a329dc3015138b
"$p" -m pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
"$p" -m pip install -r requirements.txt 'setuptools<81' mmengine mmcv==2.0.1 mmdet==3.1.0 mmpose==1.1.0 \
  --only-binary mmcv -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
"$p" -m pip check
"$p" -m scripts.inference --help
mkdir -p models/face-parse-bisent
"$p" - <<'PY'
from huggingface_hub import snapshot_download
import gdown
import torch
for repo, target, files in [
    ('TMElyralab/MuseTalk', '', ['musetalkV15/unet.pth','musetalkV15/musetalk.json']),
    ('stabilityai/sd-vae-ft-mse', 'sd-vae', ['config.json','diffusion_pytorch_model.bin']),
    ('openai/whisper-tiny','whisper',['config.json','pytorch_model.bin','preprocessor_config.json']),
    ('yzd-v/DWPose','dwpose',['dw-ll_ucoco_384.pth']),
]:
    snapshot_download(repo, local_dir='models/'+target, allow_patterns=files)
base = 'models/face-parse-bisent/'
if not gdown.download(id='154JgKpzCPW82qINcVieuPH3fZ2e0P812', output=base+'79999_iter.pth'):
    raise RuntimeError('Face parser download failed')
torch.hub.download_url_to_file('https://download.pytorch.org/models/resnet18-5c106cde.pth',
                               base+'resnet18-5c106cde.pth', hash_prefix='5c106cde')
PY
touch ../ready
