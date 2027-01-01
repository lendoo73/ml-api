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
currently has one option, `facefusion-3.9.2-local` (the default), indicating
that prediction runs locally in the video-worker container. Video processing
runs as a background job and returns a job ID for progress and result retrieval.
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
