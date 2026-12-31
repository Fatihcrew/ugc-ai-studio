"""Colab entry point. Runs in the studio environment, outside the notebook kernel."""
import json
import os
import sys
from pathlib import Path

from werkzeug.datastructures import FileStorage
from studio import ingest, render, shot, narrate, sync, duration, ff


def prepare(d, archive, settings):
    words = settings['script'].split()
    n = settings['seconds']//5
    if n not in range(8, 13) or not n <= len(words) <= n*13:
        raise ValueError(f'Use {n} to {13*n} words for this duration.')
    lines = [' '.join(words[i*len(words)//n:(i+1)*len(words)//n]) for i in range(n)]
    with archive.open('rb') as stream:
        refs = ingest(d, [FileStorage(stream, 'refs.zip')])
    count = settings['portraits']
    if not 1 <= count < len(refs):
        raise ValueError('Place presenter images first, followed by at least one product file.')
    cfg = dict(lines=lines, refs=refs, portraits=count, brief=settings['brief'],
               ai=True, sync=True, captions=True)
    (d/'manifest.tmp').write_text(json.dumps(cfg))
    (d/'manifest.tmp').replace(d/'job.json')


def verify(d, name):
    if abs(duration(d, name)-5) > .3:
        raise RuntimeError(f'Unexpected length in {name}. Inspect the source and retry.')
    ff(d, '-xerror', '-i', name, '-map', '0:v', '-f', 'null', '-')


def stage(d, mode):
    cfg = json.loads((d/'job.json').read_text())
    if mode == 'ltx':
        shot(d, 0, cfg['refs'][0], True)
        verify(d, 'generated0.mp4')
    elif mode == 'muse':
        # Test speech on the source portrait independently of LTX output.
        narrate(d, 0, cfg['lines'][0])
        shot(d, 0, cfg['refs'][0], False)
        sync(d, 0)
        verify(d, 'take.mp4')
        (d/'take.mp4').replace(d/'speech-test.mp4')
    elif mode == 'render':
        verify(d, 'generated0.mp4')
        verify(d, 'speech-test.mp4')
        render(d, lambda message: print(message, flush=True))
        if abs(duration(d, 'ad.mp4') - len(cfg['lines'])*5) > .1:
            raise RuntimeError('Export duration mismatch. Check Drive space and retry.')
        ff(d, '-xerror', '-i', 'ad.mp4', '-map', '0:v', '-map', '0:a', '-f', 'null', '-')
    else:
        raise ValueError(mode)


if __name__ == '__main__':
    mode, folder = sys.argv[1:3]
    d = Path(folder)
    if mode == 'prepare':
        prepare(d, Path(sys.argv[3]), json.loads((d/'settings.json').read_text()))
    else:
        os.environ.update(MUSE_HOME=str(Path('.muse/src').absolute()),
                          MUSE_PYTHON=str(Path('.muse/bin/python').absolute()))
        stage(d, mode)
