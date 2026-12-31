# Takeform • UGC video studio

Create a 40–60 second vertical ad from a presenter reference, optional product shots and English copy. Local editing works on CPU. Generative motion and lip sync require separately installed GPU models and remain unverified on hardware.

## Run locally

Use Linux with Python 3.12, venv, FFmpeg/ffprobe with libx264, subtitles, a font and either Flite or espeak. On Debian/Ubuntu install the system prerequisites with `sudo apt install python3-venv ffmpeg espeak fonts-dejavu-core curl git`.

```sh
bash setup.sh
.venv/bin/python -m unittest -v
.venv/bin/python app.py
```

Open http://127.0.0.1:7860 in a browser. The interface adapts to mobile screens. Keep this single-user development server private. It has no authentication or storage cleanup. Use trusted media only. For remote access use a private authenticated tunnel.

1. Choose a centered, well-lit, front-facing adult presenter first. Add center-framed product images or videos in cutaway order. ZIP members sort by full filename. Use 01, 02, etc. JPEG, PNG, WebP, MP4, M4V, MOV and WebM are supported. Limits are 32 references, 128 archive entries and 250 MiB for both request and expanded media.
2. Choose 8–12 five-second shots. Write one line per shot, ideally 9–12 spoken words. Otherwise the editor splits by word count and may cut sentences. Narration is fitted per shot. Short lines leave pauses. Captions display one shot at a time.
3. Choose motion and lip sync if installed. Render once. The editor alternates presenter and detail shots, then mixes speech, an original synthesized music loop and soft noise accents. Output is H.264/AAC, 720×1280 at 25 fps. Source audio is discarded. Short videos loop and longer ones use their opening five seconds. CPU stills use a slow zoom. Without cutaways the presenter source repeats.

## Models

- **Neural narration** — run `bash setup-voice.sh` before starting the app. This installs isolated Piper, verifies the [Lessac archive](https://github.com/rhasspy/piper/releases/tag/v0.0.2) and synthesizes a test. Review .voice/MODEL_CARD and dataset rights before advertising. To use another licensed Piper model set PIPER_MODEL to its absolute ONNX path with adjacent JSON. Without Piper the studio uses espeak or FFmpeg Flite.
- **Motion** — use `bash setup.sh gpu` on an NVIDIA host with a CUDA 12.6 compatible driver. The installer resolves pinned Torch and Diffusers requirements and checks imports and CUDA. First inference needs Hugging Face access or LTX_MODEL pointing to a complete local Diffusers directory. The UI detects runtime support, not weight availability. [LTX-Video](https://github.com/Lightricks/LTX-Video) offers a smaller 2B image-conditioned model than [Wan 2.1 I2V 14B](https://github.com/Wan-Video/Wan2.1). We use the [Diffusers image-to-video pipeline](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/pipelines/ltx/pipeline_ltx_image2video.py) with 50 steps, 121 frames, a fixed seed, the same starting image and varied action prompts. This is a memory-based choice, not a measured realism comparison.
- **Lip sync** — after setup run `bash setup-muse.sh` for [MuseTalk 1.5](https://github.com/TMElyralab/MuseTalk). Requires GPU, GitHub, PyPI, PyTorch, OpenMMLab, Hugging Face and Google Drive downloads. This optional installer uses uv and a separate Python 3.10 environment to isolate incompatible Torch, Transformers and Diffusers versions. Alternatively set MUSE_HOME and MUSE_PYTHON to absolute paths to a prepared upstream checkout and interpreter. MuseTalk runs on presenter shots only, after motion, with FP16 and batch size two. The option can also process filmed presenters without LTX. Avoid occlusion and multiple faces.

Use authorized likenesses and check model, dataset and dependency licenses for your application. Neither prompting nor a common seed locks identity. LTX can change skin, expressions, garments, lettering and fine details. Product cutaways bypass generation and use full-frame fitting with padding. Resizing, captions and encoding may affect detail. Inspect the export before use. There is no automatic identity scoring, logo verification or quality-based regeneration.

## Colab and recovery

[Open in Colab](https://colab.research.google.com/github/Fatihcrew/ugc-ai-studio/blob/main/Colab.ipynb) or upload Colab.ipynb to Colab. The notebook embeds the studio and needs no repository checkout. To refresh it after editing source files run `python make_notebook.py`.

On Android select T4, edit the settings and tap Run all. Approve Drive access and upload one ZIP with zero-padded filenames. Put all portraits of the same presenter first, set their count, then include at least one product. For 40 seconds use up to four of each, for 60 seconds up to six. References cycle within each group. The notebook divides narration by word count, with 1–13 words per five seconds. It installs isolated environments and runs LTX and MuseTalk separately on the first portrait before rendering. A previously saved LTX clip can be reused. The checks verify decodability and length only. For manual visual review run through the preview cell before starting the final cell.

The notebook saves inputs and completed stages under MyDrive/Takeform. Reuse the same ZIP bytes and settings to resume. If the Android download is blocked, open ad.mp4 in that Drive folder. The local web app uses the separate job API described below.

Under 22 GiB VRAM the worker selects 288×512 generation, upscaled for export. Larger GPUs use 576×1024. T4 uses FP16. The text encoder is unloaded before denoising, with model CPU offload and tiled VAE decoding. Each worker exits before lip sync. Allow tens of GB for environments, weights and caches. A free Colab session can expire before finishing. T4 fit, precision, Colab compatibility and render time have not been verified.

Jobs persist under jobs/<id> or UGC_JOBS. Original inputs, normalized images, script, voice segments, generated footage and completed shots remain on disk. Resume the last job in the browser after restarting. For a different browser origin, POST /jobs/<id> and monitor GET /jobs/<id>. Completed shots are reused. An interrupted shot may restart. Retrieve /jobs/<id>/ad.mp4 or copy ad.mp4 directly. Remove private job folders when finished. Run one server per job root.

## Validation scope

The CPU integration test creates synthetic fixtures, imports ZIP and video, interrupts after shot one, resumes, checks duration, frame count and audio, then decodes the complete file. Additional tests cover archive limits and web validation. GPU dependency resolution alone does not validate inference. For acceptance on GPU use consented footage and evaluate facial continuity, hand motion, mouth timing, camera movement and fine product details across all cuts.
