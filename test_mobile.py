import ast
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import mobile


class Notebook(unittest.TestCase):
    def test_embedded_files_and_gpu_guard(self):
        import subprocess
        import shutil
        notebook = json.loads(Path('Colab.ipynb').read_text())
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell['source'])
            compile(source, 'cell', 'exec')
            if 'def gpu_check' in source:
                scope = dict(shutil=shutil, subprocess=subprocess)
                exec('def gpu_check' + source.split('def gpu_check')[1].split('\ngpu_check()')[0], scope)
                with patch('shutil.which', return_value='nvidia-smi'), patch('subprocess.check_output') as gpu:
                    gpu.return_value = 'T4, 14900, 3000'
                    with self.assertRaises(RuntimeError):
                        scope['gpu_check']()
                    gpu.return_value = 'T4, 14900, 14500'
                    scope['gpu_check']()
                files = ast.literal_eval(source.split('sources = ')[1].splitlines()[0])
                self.assertEqual(files, {f:Path(f).read_text() for f in files})

    def test_zip_and_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            data = io.BytesIO()
            Image.new('RGB',(32,32),'green').save(data,'PNG')
            with zipfile.ZipFile(d/'test.zip','w') as z:
                for i in range(4):
                    z.writestr(f'{i}.png',data.getvalue())
            mobile.prepare(d,d/'test.zip',dict(script='test '*40,seconds=40,brief='',portraits=2))
            cfg=json.loads((d/'job.json').read_text())
            self.assertEqual((len(cfg['refs']),cfg['portraits']), (4,2))
            with patch('mobile.render') as render, self.assertRaises(RuntimeError):
                mobile.stage(d,'render')
            render.assert_not_called()
