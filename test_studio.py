import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image
from werkzeug.datastructures import FileStorage
from studio import ingest, render, run, ff, duration


class Pipeline(unittest.TestCase):
    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            z = io.BytesIO()
            with zipfile.ZipFile(z, 'w') as archive:
                with archive.open('../../portrait.png', 'w') as out:
                    Image.new('RGB', (360, 640), 'teal').save(out, format='PNG')
            z.seek(0)
            ff(d, '-f', 'lavfi', '-i', 'testsrc2=size=180x320:rate=25', '-t', '1', 'demo.mp4')
            with (d/'demo.mp4').open('rb') as video:
                refs = ingest(d, [FileStorage(z, 'test.zip'), FileStorage(video, 'demo.mp4')])
            self.assertEqual(refs, ['ref0.png', 'ref1.mp4'])
            (d/'job.json').write_text(json.dumps(dict(refs=refs, ai=False, sync=False, captions=True,
                lines=['Look closely at the pattern and the color.'] * 8)))
            def interrupt(status):
                if status == 'Shot 2 of 8':
                    raise InterruptedError
            with self.assertRaises(InterruptedError):
                render(d, interrupt)
            stamp = (d/'0.mp4').stat().st_mtime_ns
            render(d)
            self.assertEqual(stamp, (d/'0.mp4').stat().st_mtime_ns)
            self.assertAlmostEqual(duration(d, 'ad.mp4'), 40, delta=.05)
            info = json.loads(run(d, 'ffprobe', '-v', 'error', '-show_streams', '-of', 'json', 'ad.mp4'))
            v, a = info['streams']
            self.assertEqual((v['width'], v['height'], v['nb_frames'], a['codec_name']),
                             (720, 1280, '1000', 'aac'))
            ff(d, '-xerror', '-i', 'ad.mp4', '-f', 'null', '-')

    def test_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            z = io.BytesIO()
            with zipfile.ZipFile(z, 'w') as archive:
                for i in range(129):
                    archive.writestr(str(i), b'')
            z.seek(0)
            with self.assertRaisesRegex(ValueError, 'Too many'):
                ingest(Path(tmp), [FileStorage(z, 'big.zip')])

    def test_web(self):
        import app
        client = app.app.test_client()
        with client.get('/') as page:
            self.assertIn(b'viewport', page.data)
        self.assertEqual(client.post('/jobs', data={'shots':'7','script':'test'}).status_code, 400)
        self.assertEqual(client.get('/jobs/no-such-job').status_code, 404)
