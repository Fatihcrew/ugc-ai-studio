"""Regenerate the self-contained Colab notebook after changing the studio."""
import json
from pathlib import Path

files = ['studio.py','mobile.py','motion.py','setup.sh','setup-muse.sh','setup-voice.sh',
         'requirements.txt','requirements-gpu.in','index.html','app.py']
sources = {name: Path(name).read_text() for name in files}
cells = []


def code(source):
    cells.append(dict(cell_type='code', execution_count=None, outputs=[], metadata={},
                      source=source.splitlines(True)))


cells.append(dict(cell_type='markdown', metadata={}, source=[
    '# Takeform • T4 studio\n',
    'Choose a T4 GPU under Runtime → Change runtime type. Edit the form and tap Run all. '
    'Allow Drive access and upload one ZIP. Name files 01-face.jpg, 02-product.jpg, etc. '
    'Sort all portraits of the same person first and set the portrait count. '
    'Use trusted, authorized media. Free GPU availability and session length vary. '
    'After disconnection, rerun with the same ZIP and settings. '
    'Check both previews and review face, fabric and logos before using the ad.']))
code('''#@title Ad settings
script = "Take a closer look at the details on this piece. Here is the front in natural light. Now look at the stitching along the edges. This is how the fabric looks from a little farther back. You can see the shape and the finish from different angles. Take one more look at the color and decide if this is your style. Find the full collection in our shop today." #@param {type:"string"}
seconds = 40 #@param [40,45,50,55,60] {type:"raw"}
portraits = 1 #@param {type:"integer"}
brief = "Relaxed expression, soft daylight and gentle handheld movement." #@param {type:"string"}
neural_voice = False #@param {type:"boolean"}
settings = dict(script=script, seconds=seconds, portraits=portraits, brief=brief, neural_voice=neural_voice)
''')
code('''#@title Check memory and unpack the embedded project
import os, json, hashlib, subprocess, shutil, tempfile
from pathlib import Path
from google.colab import files, drive
from IPython.display import Video, display

def gpu_check():
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Select a T4 GPU runtime and reconnect.")
    stats = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits", "-i", "0"], text=True).strip()
    name, total, free = stats.split(",")
    print(name, round(int(total)/1024,1), "GiB total,", round(int(free)/1024,1), "GiB free")
    if int(total)<14000 or int(free)<12500:
        raise RuntimeError("Need 14000 MiB total and 12500 MiB free. Disconnect other GPU processes or reconnect to a fresh T4.")
gpu_check()
''' + 'sources = ' + repr(sources) + '''
revision = hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()[:12]
root = Path("/content") / ("takeform-" + revision)
root.mkdir(exist_ok=True)
os.chdir(root)
for filename, text in sources.items():
    (root/filename).write_text(text)
os.environ["PIP_NO_CACHE_DIR"]="1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"]="max_split_size_mb:128"
def execute(label, args, hint):
    print(label, flush=True)
    try:
        subprocess.run(args, check=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(label+" failed. "+hint+" For CUDA OOM reconnect to a clean T4. For 403 check model access. Rerun with the same ZIP and settings to reuse Drive checkpoints.") from error
''')
code('''#@title Upload your ZIP and save the job to Drive
drive.mount("/content/drive")
with tempfile.TemporaryDirectory() as tmp:
    uploads = files.upload(target_dir=tmp)
    if len(uploads)!=1 or not next(iter(uploads)).lower().endswith(".zip"):
        raise ValueError("Select exactly one ZIP.")
    data = next(iter(uploads.values()))
    if len(data)>250*1024**2:
        raise ValueError("Reduce the archive to 250 MiB or less.")
    fingerprint = hashlib.sha256(data)
    fingerprint.update(json.dumps(settings,sort_keys=True).encode())
    job = Path("/content/drive/MyDrive/Takeform") / fingerprint.hexdigest()[:24]
    job.mkdir(parents=True,exist_ok=True)
    archive = job/"references.zip"
    if not archive.exists() or archive.stat().st_size!=len(data):
        (job/"upload.tmp").write_bytes(data)
        (job/"upload.tmp").replace(archive)
    del data, uploads
(job/"settings.json").write_text(json.dumps(settings))
print(job)
''')
code('''#@title Install isolated environments and prepare references
gpu_check()
install_hint = "Check the first package error and available disk space. Retry on a fresh Python 3.12 Colab runtime."
execute("System dependencies",["apt-get","update","-qq"],install_hint)
execute("Media tools",["apt-get","install","-y","ffmpeg","espeak","python3-venv","fonts-dejavu-core"],install_hint)
execute("Studio and LTX",["bash","setup.sh","gpu"],install_hint)
if neural_voice:
    execute("Piper",["bash","setup-voice.sh"],"Check GitHub release access or turn off neural_voice.")
def worker(stage,hint,*extra):
    execute(stage,[".venv/bin/python","mobile.py",stage,str(job),*extra],hint)
if not (job/"job.json").exists():
    worker("prepare","Check ZIP integrity, portrait count and narration length.",str(archive))
''')
code('''#@title Separate model checks with downloadable Drive previews
passed = set()
for stage, preview, hint in [
    ("ltx","generated0.mp4","Check Hugging Face access and the first portrait."),
    ("muse","speech-test.mp4","Use a clear unobstructed frontal face. Check MuseTalk downloads and MMcv wheels.")]:
    try:
        gpu_check()
        if stage=="muse" and not Path(".muse/ready").exists():
            execute("MuseTalk isolated Python 3.10",["bash","setup-muse.sh"],hint)
        worker(stage,hint)
        passed.add(stage)
        display(Video(str(job/preview),embed=True,width=270))
    except Exception as error:
        print(stage, error)
if passed!={"ltx","muse"}:
    raise RuntimeError("Fix failed stages above and repeat this cell. Full render paused.")
''')
code('''#@title Render and download MP4
if passed!={"ltx","muse"}:
    raise RuntimeError("Run both model checks first.")
gpu_check()
worker("render","Inspect the last shot and check Drive space.")
print("Saved",job/"ad.mp4")
files.download(str(job/"ad.mp4"))
''')
metadata = dict(accelerator='GPU', colab=dict(gpuType='T4'), kernelspec=dict(name='python3',display_name='Python 3'))
Path('Colab.ipynb').write_text(json.dumps(dict(cells=cells,nbformat=4,nbformat_minor=4,
                                               metadata=metadata),indent=1)+'\n')
