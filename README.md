# Machine Learning FastAPI back-end

## Deploy Using Docker with NVIDIA GPU

### Prerequisites

Docker Desktop with NVIDIA GPU access enabled, an NVIDIA driver, and the NVIDIA
Container Toolkit (or the equivalent GPU support for your Docker host).

---

### Steps

1. Build and push both images from the repository root:

```shell
docker login
docker build -t lendoo73/ml-api:gpu -f Dockerfile .
docker push lendoo73/ml-api:gpu
docker build -t lendoo73/ml-rest-api-video-worker:1.0.0 -f face_swap_video_worker/Dockerfile .
docker push lendoo73/ml-rest-api-video-worker:1.0.0
```

2. On the NVIDIA-enabled desktop, clone the repository, prepare the local
   deployment files described in `deploy/DOCKERHUB_OVERVIEW.md`, and open a
   terminal in `deploy/cloudflare` to pull and start the published images:

```shell
cd path/to/ml-api/deploy/cloudflare
docker compose pull
docker compose up -d
```

The video worker uses FaceFusion 3.9.2 with CUDA and reference-based face tracking.
Its model assets are stored in the same persistent `/app/weights` volume under
`face-swap/facefusion`; the API calls the worker over the private Compose network.
The image prediction endpoint continues to use the selected Qwen model.
The default `inswapper_128` asset is listed as **Non-Commercial** in
[FaceFusion's asset licenses](https://docs.facefusion.io/introduction/licenses);
do not use it commercially without obtaining the required rights.
3. Confirm that PyTorch can see the GPU:
```shell
docker compose exec ml-rest-api python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```
The final value should be `True`. Open the application in your browser:
👉 http://localhost:8010/

Downloaded model weights are stored in the deployment folder's `model_weights`
directory and bind-mounted at `/app/weights` in both containers. Keep this
directory on the host when recreating or moving the deployment.
Local runs use the project's `weights` directory, or the directory specified by
`MODEL_WEIGHTS_DIR`. Official semantic segmentation checkpoints are stored under
`semantic-segmentation`, alongside the other task-specific weight directories.
Filename-only model overrides also use their task's weights directory; explicit
paths continue to be honored.
If an older installation has checkpoints in the project root, move them into
their matching task directory under the weights root before deploying; the
deployment host needs its own copy in `model_weights`.
Downloadable official checkpoints are ignored by Git; custom checkpoints with
distinct filenames are not. Ignoring a file does not untrack an existing Git
entry. The committed custom checkpoints use Git LFS; install Git LFS and run
`git lfs pull` after cloning. Copy the required checkpoints into each deployment
host's `model_weights` directory because the Docker images do not contain the
weights directory. A separate local FaceFusion checkout has its own Git rules
for its `.assets` directory.

The[web UI](https://github.com/lendoo73/ml-react) is served by FastAPI from the /build directory

The API docs are available at:
👉 http://localhost:8010/api/docs
👉 http://localhost:8010/api/redoc

## Sending email

`POST /api/mail/send` accepts `multipart/form-data` with `to` (recipient email),
`text` (plain text or HTML), and `image` (JPEG, PNG, GIF, or WebP attachment; up to
10 MB). Configure `MAIL_SMTP_SERVER` and `MAIL_FROM_ADDRESS`; optional SMTP settings
are listed in `deploy/sample.env`. The endpoint sends HTML as the message body and
the image as an attachment.

## Pose angles

Pose prediction endpoints accept an optional JSON-encoded `angles` parameter. Each triplet identifies three keypoints in order; the middle keypoint is the pivot. Use either three COCO keypoint names or three zero-based indices per triplet:

```json
[["left_shoulder", "left_elbow", "left_wrist"], [5, 7, 9]]
```

Send `angles` as a URL-encoded query parameter for all HTTP requests, and as a query parameter in the webcam WebSocket URL. For file uploads, only the media file (`source`) is sent in the multipart request body; `angles` is not a form field. Angle results require JSON output; combining `angles` with `output=image` or `output=video` returns a validation error. Angle results include clockwise image-plane degrees in `[0, 360)`, resolved names and indices, keypoint confidence values, and validity. Confidence values are informational; clients choose whether to use low-confidence measurements. An angle is unavailable only when its coordinates are unusable or its vectors are degenerate. Video and webcam angle requests automatically enable tracking and include each pose's `track_id`; image requests do not enable tracking.

For example, request angles for both elbows on a video upload:

```shell
curl -X POST --url-query 'angles=[["left_shoulder","left_elbow","left_wrist"],["right_shoulder","right_elbow","right_wrist"]]' \
  "http://localhost:8010/api/pose_estimation/predict/video" \
  -F "source=@bicep-curl.mp4"
```

Video JSON predictions run as background jobs. The response contains a `job_id`; use `/api/pose_estimation/predict/video/progress/{job_id}` to receive progress and the completed per-frame results.

## Face swapping

To test the working tree without building an image, run
`bash shell_scripts/run_local_docker.sh` and open `http://localhost:8020`.

The image endpoint accepts `source` (portrait) and `target` (target image)
multipart fields and runs as a background job. Its `model` query parameter accepts:

- `qwen-image-2.1-bf16-local` (default) runs the existing Diffusers backend.
- `qwen-image-2.1-gguf-q3-k-xl-local` runs the Q3_K_XL GGUF through
  `stable-diffusion.cpp`, with CPU offload enabled.
- `qwen-image-2.1-huggingface-space` uses the public [Qwen-Image-2.1 Hugging
  Face Space](https://hugging-apps-qwen-image-2-1.hf.space/) API. It uploads
  images to that Space for processing and may be slower or
  unavailable when the shared free service is busy. Set
  `FACE_SWAP_HF_SPACE_TIMEOUT` to change the generation timeout (default: 1800
  seconds). The hosted Space does not use this repository's local BFS/Viggle
  adapters, so its face-swap results may differ from the local backends.
- `qwen-image-edit-2509-gguf-q4-k-m-local` runs Qwen-Image-Edit-2509 (Q4_K_M GGUF) with
  the Lightning 4-step and BFS head LoRAs through `stable-diffusion.cpp`. Output
  is about 0.5 megapixels. Its files (about 19 GB) live in
  `weights/face-swap/qwen-image-edit-2509-gguf-q4-k-m-local/` (`diffusion_models/`,
  `text_encoders/`, `vae/`, `loras/`) and are downloaded on first use if missing.
  It needs about 16 GB of VRAM or CPU offload headroom. Set
  `FACE_SWAP_QWEN_EDIT_SD_CPP_URL` to use an already-running server with this
  model. Only one managed `sd-server` model is loaded at a time.
  Keep this model directory on a Linux filesystem (a Docker named volume on
  Windows hosts): through a Windows folder mount a single image takes over ten
  minutes, against about 80 seconds from a volume on an RTX 5060 Ti. The CUDA
  kernel cache is stored in its `cuda-cache/` subfolder, so only the first run
  compiles. `run_local_docker.sh` sets up the volume automatically.
  The Cloudflare compose file uses `ml-api-production-qwen-edit` separately:
  copy the model files into that volume before deployment, or allow the service
  to download missing files on first use. The volume also persists the CUDA cache.
- `facefusion-3.9.2-local` runs FaceFusion's image-to-image workflow in the
  local video-worker container.

The webcam WebSocket accepts the four Qwen model identifiers above; FaceFusion
is not available for webcam frames. It expects the portrait as its first binary
message, then target frames as binary messages, and returns each prediction as
a JPEG binary message.

The video endpoint accepts `source` and `target_video` multipart fields and
uses FaceFusion 3.9.2 with reference-face tracking. Its `model` query parameter
accepts `facefusion-3.9.2-local` (the default), which runs in the video-worker
container, and `minimax-h3-gguf-q4-k-m-local`, which uses the API's `sd-server`
without ComfyUI. Video processing
runs as a background job and returns a job ID for progress and result retrieval.
H3 jobs use a FIFO queue; the video progress stream and the
`/predict/video/status/{job_id}` endpoint report the current state and queue
position. Job state is in-memory and is lost if the API restarts. The frontend
stores job IDs and display metadata in browser local storage (not uploaded media),
reconnects to active jobs after a page reload, and retains completed outputs
until the user retrieves them. Uploaded and generated videos are held in temporary
files while processing; the generated file is removed after result retrieval.
H3 processes sequential chunks of at most 15 seconds at 24 fps, approximately
672x384 pixels (aspect ratio preserved), applies the learned H3 latent
upscaler, then concatenates them and remuxes the target's original audio.
Output is resized to the source video's exact dimensions. Audio is encoded as
AAC; no generated H3 audio is used.
H3 requires `5 + 17k` frames, so full chunks use 345 frames (14.375 seconds)
to keep even internally padded generation within the 15-second limit.
The last chunk is trimmed to the target duration. Independently generated chunks
may have visible seams; this uses learned latent upscaling but not the custom
ComfyUI LongTake continuation workflow. A 15-second limit reduces memory use
but does not guarantee that every clip fits a 16 GB GPU.

Place these files in `weights/face-swap/minimax-h3-gguf-q4-k-m-local/`:

- `diffusion_models/minimax_h3_ref2va_pruned-Q4_K_M.gguf` from `leejet/MiniMax-H3-GGUF`
- `text_encoders/Qwen3VL-4B-Instruct-Q4_K_M.gguf` from `Qwen/Qwen3-VL-4B-Instruct-GGUF`
- `text_encoders/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf` from the same repository
- `clip_projections/mmh3-4b-ClipProj-v3.1.safetensors`
- `vae/minimax_h3_video_vae_fp16.safetensors`
- `vae/minimax_h3_audio_vae_fp32.safetensors`
- `loras/minimax_h3_head_swap_v1.0_r32.safetensors`
- `loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors`
- `latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`

Missing H3 base files produce an explicit job error. The learned upscaler is
downloaded on first use from the pinned
`LBH-123-AI/Minimax_h3_latent_Upscaler` revision and SHA-256 verified before
loading; the Docker volume keeps it for later runs.
Use a Linux filesystem/Docker volume on Windows hosts. Set
`FACE_SWAP_H3_SD_CPP_URL` for an external server, or let the API manage it.
`shell_scripts/run_local_docker.sh` automatically mirrors installed H3 weights
into `ml-api-local-h3` (override with `H3_VOLUME`) and runs the working tree
in the published runtime image without building or deploying it.
`FACE_SWAP_H3_CHUNK_TIMEOUT` controls each chunk's timeout (default 7200 seconds);
timed-out generation jobs are cancelled. H3 and Qwen share one managed server.
For the local 16 GB GPU, set `FACE_SWAP_H3_LOW_MEMORY=1` before starting the API.
This opt-in profile uses 73-frame (3.04-second) chunks, a 256x160 generation
pixel budget with the target's aspect ratio, and learned latent upscaling up to
about 1 megapixel (enough for a 1280x800 source). It also enables segmented
computation, a 0.25 GiB attention-grouping target, an 8 GiB managed VRAM budget
and 12 GiB RAM budget, CPU video-VAE execution, and immediate idle weight
unloading to leave room for VAE/upscaler work.
The final MP4 is Lanczos-scaled to the source dimensions regardless of profile.
These budgets are not caps on total GPU or process memory.
The local Docker script enables this profile by default; set the variable to `0`
to test the original larger profile. External H3 servers must be configured with
the matching execution flags themselves.
The frontend video selector exposes H3 as an experimental option alongside
FaceFusion, which remains the default.
This integration is experimental. A real 16-second inference using the
low-memory profile completed six chunks, concatenation and original-audio remux
in 2,475 seconds (41 minutes 15 seconds). The saved MP4 decoded successfully and
contained 384 frames at 24 fps, 256x160 video, and 16 seconds of AAC audio.
Peak total GPU use was 15,001 MiB (including other GPU consumers); peak container
memory was 14.76 GiB including reclaimable file cache, with peak anonymous RAM
of 5.71 GiB and no OOM or memory-limit events. This earlier synthetic test used the previous low-resolution upscale setting
and a repeated portrait plus a soundtrack; it is not validation of arbitrary
moving footage, identity fidelity, or production throughput.

After raising the low-memory learned-upscale target, a real 73-frame (3.04-second)
synthetic H3 chunk completed generation and learned upscaling at 1280x800 in
842 seconds, without an OOM. Its standalone full-resolution DGL stage took about
38 seconds. A full-resolution 226-frame (9.42-second) DGL test was rejected by
the configured memory budget: the upscaler segment needed 9699 MiB against a
9187 MiB budget. Keep low-memory chunks at 73 frames; a 10-second chunk is not
a memory reduction and does not fit the tested full-resolution upscale profile.

The larger 16-second 672x384 test was stopped after 31 minutes without completing
its first chunk. Forcing segmentation alone also did not complete its first
full-size chunk within a 20-minute test window. Use the low-memory profile for
local testing; do not assume 14.375-second full-resolution chunks fit or finish
in a practical time on a 16 GB GPU. Processing remains very slow, so keep H3
as asynchronous background jobs rather than a synchronous HTTP request.

The default `inswapper_128` asset is listed as **Non-Commercial** in
[FaceFusion's asset licenses](https://docs.facefusion.io/introduction/licenses);
do not use it commercially without obtaining the required rights.

Use `POST /api/face_swap/predict/image?model=facefusion-3.9.2-local` or
`POST /api/face_swap/predict/image?model=qwen-image-2.1-bf16-local`, or
`POST /api/face_swap/predict/video?model=facefusion-3.9.2-local`.
The image endpoint accepts multipart `source` and `target` images and returns
HTTP 202 with a `job_id`, rather than the JPEG directly. Poll
`GET /api/face_swap/predict/image/progress/{job_id}` until `status` is
`completed` or `failed`. A completed response contains
`result.download_url`; fetch that URL to retrieve the JPEG. A failed response
contains `error`. Jobs and image results are held in memory and are lost when
the API process restarts.
Connect to `ws://<host>/api/face_swap/predict/webcam?model=qwen-image-2.1-gguf-q3-k-xl-local`
for webcam frames.

The BF16 backend requires a CUDA-enabled GPU and compatible CUDA-enabled PyTorch.
When running outside Docker, the GGUF backend requires a `sd-server` executable
from `stable-diffusion.cpp`; set `FACE_SWAP_SD_CPP_SERVER_PATH` to its path, or
put it on `PATH`. The Docker image includes its own CUDA-enabled `sd-server`. It
starts the server on first use, downloads missing model assets
from Hugging Face, and stores them under
`weights/face-swap/qwen-image-2.1-gguf-q3-k-xl-local/` (ignored by Git). Set
`FACE_SWAP_SD_CPP_URL` to use an already-running compatible server instead; that
server must have the matching model and both LoRAs available. Optional settings
are `FACE_SWAP_SD_CPP_PORT` (default `1235`),
`FACE_SWAP_SD_CPP_STARTUP_TIMEOUT` (default `900` seconds), and
`FACE_SWAP_SD_CPP_TIMEOUT` (default `1800` seconds per generation).

On the available 4 GB RTX 500 Ada Laptop GPU, one 512×512 test image took about
80 seconds with CPU offload. The GGUF backend limits generated images to about
512×512 pixels to fit this GPU. The Docker host must provide NVIDIA GPU support
and a compatible NVIDIA driver.
To use a separately managed server instead, set `FACE_SWAP_SD_CPP_URL` to its
reachable URL. The base Qwen
model and adapters have separate license terms, including non-commercial
research/evaluation restrictions; check the model cards before redistribution
or deployment. Use only media for which you have permission.
