import json
import os
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import Flask, abort, request, send_file

from studio import LIMIT, ingest, render

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = LIMIT
ROOT = Path(os.environ.get('UGC_JOBS', 'jobs')).resolve()
ROOT.mkdir(exist_ok=True, parents=True)
if Path(".muse/ready").exists():
    os.environ.setdefault("MUSE_HOME", str(Path(".muse/src").absolute()))
    os.environ.setdefault("MUSE_PYTHON", str(Path(".muse/bin/python").absolute()))
pool = ThreadPoolExecutor(max_workers=1)
active = {}
lock = threading.Lock()


def valid(job):
    return len(job) == 32 and all(c in "0123456789abcdef" for c in job)


def capabilities():
    try:
        import torch
        import diffusers
        gpu = torch.cuda.is_available() and hasattr(diffusers, 'LTXImageToVideoPipeline')
    except (ImportError, RuntimeError):
        gpu = False
    muse = (Path(os.getenv('MUSE_HOME', ''))/'models/musetalkV15/unet.pth').is_file()
    return dict(ai=gpu, sync=bool(muse and os.getenv('MUSE_PYTHON')))


def work(d):
    def update(msg):
        active[d] = msg
    try:
        render(d, update)
        (d/'error').unlink(missing_ok=True)
    except Exception as exc:
        app.logger.exception('Render failed')
        (d/'error').write_text(str(exc)[:600])
    finally:
        with lock:
            active.pop(d, None)


def enqueue(d):
    with lock:
        if d not in active and not (d/'ad.mp4').exists():
            active[d] = 'Queued'
            pool.submit(work, d)
    return dict(id=d.name)


@app.get('/')
def index():
    return send_file('index.html')


@app.get('/options')
def options():
    return capabilities()


@app.post('/jobs')
def create():
    fields = request.form
    words = fields.get('script', '').split()
    n = int(fields.get('shots', '0')) if fields.get('shots') in ('8','9','10','11','12') else 0
    if not n or not n <= len(words) <= 13*n or any(len(w) > 28 for w in words):
        return 'Use 1–13 words per shot and words up to 28 characters.', 400
    caps = capabilities()
    if any(key in fields and not caps[key] for key in caps):
        return 'Selected model is unavailable', 400
    lines = [' '.join(words[i*len(words)//n:(i+1)*len(words)//n]) for i in range(n)]
    if len(fields['script'].strip().splitlines()) == n:
        custom = [s.strip() for s in fields['script'].strip().splitlines()]
        if all(1 <= len(s.split()) <= 13 for s in custom):
            lines = custom
    d = ROOT/uuid.uuid4().hex
    d.mkdir()
    try:
        refs = ingest(d, request.files.getlist('media'))
        cfg = dict(lines=lines, refs=refs, brief=fields.get('brief','')[:400],
                   captions='captions' in fields, ai='ai' in fields, sync='sync' in fields)
        (d/'job.json').write_text(json.dumps(cfg))
    except Exception:
        shutil.rmtree(d)
        return 'Check reference formats, archive contents and upload size.', 400
    return enqueue(d), 202


@app.route('/jobs/<job>', methods=['GET','POST'])
def status(job):
    if not valid(job): abort(404)
    d = ROOT/job
    if not (d/'job.json').exists():
        abort(404)
    if request.method == 'POST':
        return enqueue(d)
    if (d/'ad.mp4').exists():
        return dict(state='done', message='Ready to download')
    if d in active:
        return dict(state='running', message=active.get(d, 'Finishing'))
    error = d/'error'
    return dict(state='paused', message=error.read_text() if error.exists() else 'Interrupted')


@app.get('/jobs/<job>/ad.mp4')
def video(job):
    if not valid(job): abort(404)
    path = ROOT/job/'ad.mp4'
    if not path.is_file():
        abort(404)
    return send_file(path, conditional=True)


if __name__ == '__main__':
    app.run(port=7860)
