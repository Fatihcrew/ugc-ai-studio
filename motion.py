"""Short-lived GPU worker releases all CUDA allocations before face processing."""
import gc
import json
import os
import subprocess
import sys
from pathlib import Path


def generate(d, i):
    import torch
    from PIL import Image
    from diffusers import LTXImageToVideoPipeline

    if not torch.cuda.is_available():
        raise RuntimeError('LTX requires a CUDA runtime')
    low = torch.cuda.get_device_properties(0).total_memory < 22 * 1024**3
    width, height = (288, 512) if low else (576, 1024)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = os.getenv('LTX_MODEL', 'Lightricks/LTX-Video')
    from transformers import T5EncoderModel, T5TokenizerFast

    # Keep the large text encoder out of host RAM and unload before denoising.
    encoder = T5EncoderModel.from_pretrained(model, subfolder='text_encoder',
                                             torch_dtype=dtype, device_map={'': 0})
    text = LTXImageToVideoPipeline(scheduler=None, vae=None, transformer=None,
                                    text_encoder=encoder,
                                    tokenizer=T5TokenizerFast.from_pretrained(model, subfolder='tokenizer'))
    actions = ['slight nod and relaxed smile', 'small shift in posture and a blink',
               'gentle head tilt and smile', 'brief glance down then back to camera']
    brief = json.loads((d/'job.json').read_text())['brief']
    prompt = ('Realistic vertical smartphone footage in natural daylight. The same adult presenter '
              'looks into the lens, subtle breathing, natural skin texture, soft handheld camera drift, '
              'unchanged clothing, face, fabric stitching, colors and branding. One continuous shot, '
              + actions[(i//2) % len(actions)] + '. ' + brief)
    with torch.inference_mode():
        embeddings = text.encode_prompt(prompt, device=torch.device('cuda'),
            negative_prompt='plastic skin, morphing, distortion, jitter, flicker, cuts, text overlays')
    del text, encoder
    gc.collect()
    torch.cuda.empty_cache()
    pipe = LTXImageToVideoPipeline.from_pretrained(
        model, text_encoder=None, tokenizer=None, torch_dtype=dtype, low_cpu_mem_usage=True)
    pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()
    frames = pipe(image=Image.open(d/'anchor.png').convert('RGB'),
                  prompt_embeds=embeddings[0], prompt_attention_mask=embeddings[1],
                  negative_prompt_embeds=embeddings[2], negative_prompt_attention_mask=embeddings[3],
                  width=width, height=height, num_frames=121, frame_rate=24,
                  generator=torch.Generator('cpu').manual_seed(741),
                  num_inference_steps=50).frames[0]
    if len(frames) != 121 or any(frame.getbbox() is None for frame in frames):
        raise RuntimeError('Invalid frames from LTX. Check precision and model compatibility.')
    with subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{width}x{height}', '-r', '24', '-i', '-', '-c:v', 'libx264',
                           '-crf', '15', '-pix_fmt', 'yuv420p', 'motion.mp4'],
                          cwd=d, stdin=subprocess.PIPE) as encoder:
        for frame in frames:
            encoder.stdin.write(frame.convert('RGB').tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Motion encode failed')
    (d/'motion.mp4').replace(d/f'generated{i}.mp4')


if __name__ == '__main__':
    generate(Path(sys.argv[1]), int(sys.argv[2]))
