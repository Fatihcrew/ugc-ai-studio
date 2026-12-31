"""One immutable render directory per ad. Only atomically committed shots are reused."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

LIMIT = 250 * 1024**2
STILLS = {'.jpg', '.jpeg', '.png', '.webp'}
MOVIES = {'.mp4', '.mov', '.webm', '.m4v'}
Image.MAX_IMAGE_PIXELS = 24_000_000


def ingest(folder, uploads):
    refs = []
    remaining = LIMIT

    def add(name, stream):
        nonlocal remaining
        suffix = Path(name).suffix.lower()
        if suffix not in STILLS | MOVIES:
            return
        if len(refs) >= 32:
            raise ValueError('Maximum 32 references')
        path = folder / f'ref{len(refs)}{suffix}'
        with path.open('wb') as out:
            while chunk := stream.read(1024**2):
                remaining -= len(chunk)
                if remaining < 0:
                    raise ValueError('Expanded files exceed 250 MiB')
                out.write(chunk)
        if suffix in STILLS:
            with Image.open(path, formats=['JPEG', 'PNG', 'WEBP']) as im:
                ImageOps.exif_transpose(im).convert('RGB').save(path.with_suffix('.png'))
            path = path.with_suffix('.png')
        refs.append(path.name)

    for upload in uploads:
        if upload.filename.lower().endswith('.zip'):
            with zipfile.ZipFile(upload.stream) as archive:
                if len(archive.infolist()) > 128:
                    raise ValueError('Too many archive entries')
                for item in sorted(archive.infolist(), key=lambda i: i.filename):
                    if not item.is_dir() and not item.filename.startswith('__MACOSX'):
                        with archive.open(item) as stream:
                            add(item.filename, stream)
        else:
            add(upload.filename, upload.stream)
    if not refs:
        raise ValueError('Choose images or video')
    return refs


def run(d, *args):
    result = subprocess.run(args, cwd=d, capture_output=True, text=True, errors='replace', timeout=600)
    if result.returncode:
        raise RuntimeError(result.stderr[-600:] or 'Media command failed')
    return result.stdout


def ff(d, *args):
    run(d, 'ffmpeg', '-nostdin', '-y', '-v', 'error', '-filter_threads', '2', *args)


def duration(d, name):
    return float(run(d, 'ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                     '-of', 'csv=p=0', name))


def narrate(d, i, line):
    (d/'line.txt').write_text(line)
    voice = Path(__file__).resolve().parent/'.voice'
    model = os.getenv('PIPER_MODEL')
    if not model and (voice/'ready').exists():
        model = str(voice/'en-us-lessac-medium.onnx')
    if model:
        with (d/'line.txt').open() as source:
            subprocess.run([str(voice/'bin/piper') if (voice/'bin/piper').exists() else 'piper',
                            '-m', model, '-f',
                            str(d/'raw.wav')], stdin=source, check=True)
    elif shutil.which('espeak'):
        run(d, 'espeak', '-f', 'line.txt', '-w', 'raw.wav')
    else:
        ff(d, '-f', 'lavfi', '-i', 'flite=textfile=line.txt:voice=slt', 'raw.wav')
    speed = max(0.95, duration(d, 'raw.wav') / 4.55)
    ff(d, '-i', 'raw.wav', '-af', f'atempo={speed},loudnorm=I=-16:TP=-2:LRA=7,adelay=120,apad',
       '-t', '5', '-ar', '48000', '-ac', '1', f'{i}.wav')


def shot(d, i, ref, ai):
    # Alternate presenter with original product footage, keeping logos out of diffusion.
    source = ref
    crop = 'scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,setsar=1'
    if i % 2:
        crop = 'scale=720:960:force_original_aspect_ratio=decrease,pad=720:1280:(ow-iw)/2:80,setsar=1'

    def media_input(name):
        suffix = Path(name).suffix
        if suffix in MOVIES:
            return ['-protocol_whitelist', 'file', '-f',
                    'matroska' if suffix == '.webm' else 'mov', '-i', name]
        return ['-i', name]

    if ai:
        source = f'generated{i}.mp4'
        if not (d/source).exists():
            ff(d, *media_input(ref), '-vf', crop, '-frames:v', '1', 'anchor.png')
            subprocess.run([sys.executable, str(Path(__file__).with_name('motion.py').resolve()),
                            str(d), str(i)], check=True)
    if Path(source).suffix in MOVIES:
        inputs = ['-stream_loop', '-1', *media_input(source)]
        vf = crop + ',fps=25'
    else:
        inputs = ['-i', source]
        zoom = '1.07-on*0.00055' if i % 3 else '1+on*0.00055'
        if i % 2:
            zoom = '1'
        vf = crop + ",scale=2160:3840,zoompan=z='" + zoom + "':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=125:s=720x1280:fps=25"
    ff(d, *inputs, '-vf', vf, '-an', '-t', '5', '-pix_fmt', 'yuv420p',
       '-preset', 'veryfast', '-crf', '16', '-c:v', 'libx264', 'take.mp4')


def sync(d, i):
    # Upstream MuseTalk constructs shell commands. Give it only generated safe paths.
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        root = Path(tmp)
        shutil.copy(d/'take.mp4', root/'face.mp4')
        shutil.copy(d/f'{i}.wav', root/'speech.wav')
        config = root/'task.yaml'
        config.write_text(json.dumps({'scene': dict(video_path=str(root/'face.mp4'),
                                                   audio_path=str(root/'speech.wav'),
                                                   result_name='sync.mp4')}))
        subprocess.run([os.environ['MUSE_PYTHON'], '-m', 'scripts.inference',
                        '--inference_config', str(config), '--result_dir', str(root/'out'),
                        '--version', 'v15', '--use_float16', '--batch_size', '2',
                        '--unet_model_path', 'models/musetalkV15/unet.pth',
                        '--unet_config', 'models/musetalkV15/musetalk.json'],
                       cwd=os.environ['MUSE_HOME'], check=True)
        shutil.copy(root/'out/v15/sync.mp4', d/'take.mp4')


def soundtrack(d, count):
    # Original repeating plucked chord pattern and short filtered noise at cuts.
    notes = [196, 246.94, 293.66, 369.99, 164.81, 220, 261.63, 329.63]
    tune = '+'.join(f'between(mod(t,4),{j/2},{(j+1)/2})*sin(2*PI*{hz}*t)'
                    for j, hz in enumerate(notes))
    music = f"aevalsrc='0.065*({tune})*exp(-6*mod(t,0.5))*min(1,mod(t,0.5)*200)':s=48000"
    ff(d, '-f', 'lavfi', '-i', music, '-f', 'lavfi', '-i', 'anoisesrc=r=48000:a=0.13:seed=5',
       '-filter_complex', "[1:a]lowpass=f=1800,volume='exp(-18*mod(t,5))':eval=frame[s];"
       f"[0:a][s]amix=normalize=0,afade=t=out:st={count*5-1}:d=1", '-t', str(count*5), 'bed.wav')


def render(d, update=print):
    cfg = json.loads((d/'job.json').read_text())
    refs, lines = cfg['refs'], cfg['lines']
    n = len(lines)
    for i, line in enumerate(lines):
        final = d/f'{i}.mp4'
        if final.exists() and (d/f'{i}.wav').exists():
            continue
        update(f'Shot {i+1} of {n}')
        presenter = i % 2 == 0
        count = cfg.get('portraits', 1)
        choices = refs[:count] if presenter else (refs[count:] or refs)
        ref = choices[(i//2) % len(choices)]
        narrate(d, i, line)
        shot(d, i, ref, presenter and cfg['ai'])
        if presenter and cfg['sync']:
            sync(d, i)
        caption = re.sub(r'[{}\\]', '', line)
        if cfg['captions']:
            (d/'cue.srt').write_text('1\n00:00:00,100 --> 00:00:04,900\n' +
                                     textwrap.fill(caption, 29) + '\n')
        vf = 'fps=25,scale=720:1280,setsar=1,tpad=stop_mode=clone:stop_duration=1'
        if cfg['captions']:
            vf += ",subtitles=cue.srt:force_style='Fontsize=10,Bold=1,Outline=1,MarginV=46'"
        ff(d, '-i', 'take.mp4', '-vf', vf, '-frames:v', '125', '-an', '-pix_fmt', 'yuv420p',
           '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17', 'part.mp4')
        if abs(duration(d, 'part.mp4') - 5) > .01:
            raise ValueError('Incomplete shot')
        (d/'part.mp4').replace(final)
    update('Mixing and exporting')
    for ext in ('mp4', 'wav'):
        (d/f'{ext}.list').write_text(''.join(f"file '{i}.{ext}'\n" for i in range(n)))
    soundtrack(d, n)
    ff(d, '-f', 'concat', '-i', 'mp4.list', '-f', 'concat', '-i', 'wav.list', '-i', 'bed.wav',
       '-filter_complex', '[1:a][2:a]amix=normalize=0:duration=first,alimiter=limit=0.95:latency=1[a]',
       '-map', '0:v', '-map', '[a]', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k',
       '-movflags', '+faststart', 'export.mp4')
    (d/'export.mp4').replace(d/'ad.mp4')
