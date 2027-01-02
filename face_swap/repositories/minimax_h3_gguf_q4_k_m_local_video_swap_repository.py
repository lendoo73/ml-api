import base64
import hashlib
import json
import math
import os
import secrets
import subprocess
import tempfile
import time
from fractions import Fraction
from io import BytesIO
from pathlib import Path

from PIL import Image

from face_swap.repositories.qwen_image_21_gguf_q3_k_xl_local_face_swap_repository import (
    QwenImage21GgufQ3KxlLocalFaceSwapRepository,
    _SERVER_LOCK,
    _encode_png,
)
from utils.model_weights import model_weights_dir

WEIGHTS_DIR = model_weights_dir("face-swap", "minimax-h3-gguf-q4-k-m-local")
FPS = 24
CHUNK_SECONDS = 15
UPSCALE_PIXEL_BUDGET = 1024 * 1024
# H3 rounds output upward to 5 + 17k frames. Keep that rounded output below 15 s.
MAX_CHUNK_FRAMES = 5 + 17 * ((FPS * CHUNK_SECONDS - 5) // 17)
UPSCALE_REPO_ID = "LBH-123-AI/Minimax_h3_latent_Upscaler"
UPSCALE_REVISION = "ac1ced10fad08fc720546129b2470cbc1d9979dc"
UPSCALE_REMOTE_FILE = (
    "minimax_h3_latent_upscaler_3d_conv_v1/"
    "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
)
UPSCALE_SHA256 = "4f57821f5837f32f7142b67d815606dbd7550f194e5c769f7d6c3f83b146a5e6"
ASSETS = {
    "diffusion_model": "diffusion_models/minimax_h3_ref2va_pruned-Q4_K_M.gguf",
    "text_encoder": "text_encoders/Qwen3VL-4B-Instruct-Q4_K_M.gguf",
    "vision_projector": "text_encoders/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
    "connector": "clip_projections/mmh3-4b-ClipProj-v3.1.safetensors",
    "vae": "vae/minimax_h3_video_vae_fp16.safetensors",
    "audio_vae": "vae/minimax_h3_audio_vae_fp32.safetensors",
    "head_lora": "loras/minimax_h3_head_swap_v1.0_r32.safetensors",
    "turbo_lora": "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
    "latent_upscaler": f"latent_upscale_models/{UPSCALE_REMOTE_FILE}",
}
WORKFLOW_PATH = (
    Path(__file__).resolve().parents[1]
    / "workflows"
    / "minimax_h3_head_swap_latent_upscale.dgl"
)
PROMPT = (
    "head_swap: Replace the head of the person in <Video 1> with the identity, "
    "facial features, hair and head shape from <Picture 1>. Preserve the original "
    "video's body, clothing, head pose, expression, gaze, motion, camera and "
    "background. Blend the head naturally with consistent lighting and skin tones."
)


class MinimaxH3GgufQ4KmLocalVideoSwapRepository(
    QwenImage21GgufQ3KxlLocalFaceSwapRepository
):
    server_url_env = "FACE_SWAP_H3_SD_CPP_URL"
    weights_dir = WEIGHTS_DIR

    def __init__(self, server_url: str | None = None):
        super().__init__(server_url)
        setting = os.getenv("FACE_SWAP_H3_LOW_MEMORY", "0")
        if setting not in {"0", "1"}:
            raise ValueError("FACE_SWAP_H3_LOW_MEMORY must be 0 or 1.")
        self.low_memory = setting == "1"
        self.max_chunk_frames = 73 if self.low_memory else MAX_CHUNK_FRAMES
        self.pixel_budget = 256 * 160 if self.low_memory else 384 * 672

    def swap_video(self, reference_bytes, video_path, progress_callback=None) -> str:
        with Image.open(BytesIO(reference_bytes)) as image:
            reference = image.convert("RGB")
        metadata = _probe(video_path)
        video = next(
            (stream for stream in metadata["streams"] if stream["codec_type"] == "video"),
            None,
        )
        if video is None:
            raise ValueError("H3 head swap requires a video stream.")
        duration = float(metadata["format"]["duration"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("H3 head swap requires a positive, finite video duration.")
        source_width, source_height = int(video["width"]), int(video["height"])
        width, height = _dimensions(source_width, source_height, self.pixel_budget)
        upscale_width, upscale_height = _dimensions(
            source_width, source_height, UPSCALE_PIXEL_BUDGET
        )
        upscale_width = max(width, upscale_width)
        upscale_height = max(height, upscale_height)
        total_frames = _duration_frame_count(_video_duration(video, duration), FPS)
        chunks = math.ceil(total_frames / self.max_chunk_frames)
        descriptor, output = tempfile.mkstemp(prefix="h3_swap_", suffix=".mp4")
        os.close(descriptor)
        try:
            with tempfile.TemporaryDirectory(prefix="h3_chunks_") as work:
                # Hold the same managed-server lock as Qwen across the entire job.
                with _SERVER_LOCK:
                    if not self._external_url:
                        self._ensure_server()
                    completed = []
                    for index in range(chunks):
                        offset = index * self.max_chunk_frames
                        frames = min(self.max_chunk_frames, total_frames - offset)
                        target = Path(work) / f"target_{index:05d}.avi"
                        _run([
                            "ffmpeg", "-i", video_path, "-ss", str(offset / FPS),
                            "-an", "-vf",
                            f"fps={FPS},scale={width}:{height},setsar=1,tpad=stop_mode=clone:stop_duration=1",
                            "-frames:v", str(max(5, frames)), "-c:v", "mjpeg", str(target),
                        ])
                        generated = Path(work) / f"generated_{index:05d}.mp4"
                        self._generate_chunk(
                            reference, target, generated, width, height, frames,
                            upscale_width, upscale_height,
                        )
                        normalized = Path(work) / f"chunk_{index:05d}.mp4"
                        # H3 aligns latent frame counts; trim excess or pad the tail
                        # so chunk boundaries and the source soundtrack stay aligned.
                        _run([
                            "ffmpeg", "-i", str(generated), "-an", "-vf",
                            f"fps={FPS},scale={source_width}:{source_height}:flags=lanczos,"
                            "setsar=1,tpad=stop_mode=clone:stop_duration=1",
                            "-frames:v", str(frames), "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", str(normalized),
                        ])
                        completed.append(normalized)
                        if progress_callback:
                            progress_callback(index + 1, chunks + 1)
                manifest = Path(work) / "concat.txt"
                manifest.write_text(
                    "".join(f"file '{path.name}'\n" for path in completed),
                    encoding="utf-8",
                )
                _run([
                    "ffmpeg", "-f", "concat", "-safe", "1", "-i", str(manifest),
                    "-i", video_path, "-map", "0:v:0", "-map", "1:a:0?",
                    "-c:v", "copy", "-c:a", "aac", "-t", f"{duration:.12f}",
                    "-movflags", "+faststart", output,
                ])
                result = _probe(output)
                result_video = next(
                    (s for s in result["streams"] if s["codec_type"] == "video"),
                    None,
                )
                if result_video is None:
                    raise RuntimeError("H3 head swap produced no video stream.")
                if (
                    int(result_video["width"]) != source_width
                    or int(result_video["height"]) != source_height
                ):
                    raise RuntimeError("H3 head swap output resolution does not match the source video.")
                if abs(float(result["format"]["duration"]) - duration) > 2 / FPS:
                    raise RuntimeError("H3 result duration does not match the target video.")
                if any(s["codec_type"] == "audio" for s in metadata["streams"]) and not any(
                    s["codec_type"] == "audio" for s in result["streams"]
                ):
                    raise RuntimeError("H3 head swap did not preserve the source audio.")
            if progress_callback:
                progress_callback(chunks + 1, chunks + 1)
            return output
        except Exception:
            Path(output).unlink(missing_ok=True)
            raise

    def _generate_chunk(
        self, reference, target, output, width, height, frames, upscale_width, upscale_height
    ):
        if not 1 <= frames <= self.max_chunk_frames:
            raise ValueError("H3 chunk frame count exceeds the 15-second limit.")
        timeout = int(os.getenv("FACE_SWAP_H3_CHUNK_TIMEOUT", "7200"))
        if timeout <= 0:
            raise ValueError("FACE_SWAP_H3_CHUNK_TIMEOUT must be positive.")
        generation_frames = 5 + 17 * max(0, math.ceil((frames - 5) / 17))
        upscale_source = _render_dgl_source(
            frames=generation_frames,
            seed=secrets.randbelow(2**63 - 1),
            upscale_latent_width=upscale_width // 16,
            upscale_latent_height=upscale_height // 16,
        )
        generation_payload = {
            "prompt": PROMPT,
            "width": width,
            "height": height,
            "video_frames": generation_frames,
            "fps": FPS,
            "ref_images": [_encode_png(reference)],
            "ref_videos": [
                base64.b64encode(target.read_bytes()).decode("ascii")
            ],
            "sample_params": {
                "sample_method": "euler",
                "sample_steps": 4,
                "scheduler": "simple",
                "guidance": {"txt_cfg": 1.0},
            },
            "lora": [
                {"path": Path(ASSETS["head_lora"]).name, "multiplier": 1.0},
                {"path": Path(ASSETS["turbo_lora"]).name, "multiplier": 0.95},
            ],
            "vae_tiling_params": {"enabled": True, "temporal_tiling": True},
            "output_format": "mp4",
        }
        response = self._session.post(
            f"{self._server_url}/sdcpp/v1/vid_gen",
            json=generation_payload,
            timeout=(15, 120),
        )
        if not response.ok:
            detail = response.text.strip() or response.reason
            raise RuntimeError(
                f"sd-server rejected H3 video generation with HTTP "
                f"{response.status_code}: {detail}"
            )
        response.raise_for_status()
        job_id = response.json().get("id")
        if not job_id:
            raise RuntimeError("sd-server returned no H3 video job ID.")
        deadline = time.monotonic() + timeout

        def wait_for_job(job_id, stage):
            while time.monotonic() < deadline:
                status_response = self._session.get(
                    f"{self._server_url}/sdcpp/v1/jobs/{job_id}", timeout=30
                )
                status_response.raise_for_status()
                job = status_response.json()
                if job.get("status") == "completed":
                    return job.get("result") or {}
                if job.get("status") in {"failed", "cancelled"}:
                    raise RuntimeError(f"H3 {stage} failed: {job.get('error')}")
                time.sleep(2)
            cancel_response = self._session.post(
                f"{self._server_url}/sdcpp/v1/jobs/{job_id}/cancel", timeout=30
            )
            cancel_response.raise_for_status()
            raise TimeoutError(
                f"H3 {stage} exceeded {timeout} seconds and was cancelled."
            )

        generated = wait_for_job(job_id, "video generation")
        if generated.get("mime_type") != "video/mp4" or not generated.get("b64_json"):
            raise RuntimeError("sd-server completed H3 without an MP4 payload.")
        generated_video = base64.b64decode(generated["b64_json"], validate=True)
        if not generated_video:
            raise RuntimeError("sd-server returned an empty H3 video.")

        upscale_payload = {
            "source": upscale_source,
            "inputs": {
                "generated_video_data": {
                    "type": "bytes",
                    "value": base64.b64encode(generated_video).decode("ascii"),
                },
            },
        }
        response = self._session.post(
            f"{self._server_url}/sdcpp/v1/dgl/jobs",
            json=upscale_payload,
            timeout=(15, 120),
        )
        if not response.ok:
            detail = response.text.strip() or response.reason
            raise RuntimeError(
                f"sd-server rejected H3 learned upscaling with HTTP "
                f"{response.status_code}: {detail}"
            )
        response.raise_for_status()
        job_id = response.json().get("id")
        if not job_id:
            raise RuntimeError("sd-server returned no H3 upscaling job ID.")
        result = wait_for_job(job_id, "learned upscaling")
        media = next(
            (
                item for item in result.get("media", [])
                if item.get("name") == "result"
            ),
            None,
        )
        if media is None or media.get("mime_type") != "video/mp4":
            raise RuntimeError("sd-server completed H3 without an MP4 media result.")
        if not media.get("b64_json"):
            error = media.get("error")
            raise RuntimeError(
                f"sd-server did not inline the H3 MP4 result: {error or 'missing payload'}"
            )
        data = base64.b64decode(media["b64_json"], validate=True)
        if not data:
            raise RuntimeError("sd-server returned an empty H3 learned-upscaled video.")
        output.write_bytes(data)

    def _download_model_files(self):
        paths = {key: self.weights_dir / path for key, path in ASSETS.items()}
        required = [path for key, path in paths.items() if key != "latent_upscaler"]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise RuntimeError("Missing H3 model files: " + ", ".join(missing))
        upscaler_path = paths["latent_upscaler"]
        if not upscaler_path.is_file():
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as error:
                raise RuntimeError(
                    "The H3 learned latent upscaler requires huggingface_hub."
                ) from error
            upscaler_path.parent.mkdir(parents=True, exist_ok=True)
            hf_hub_download(
                repo_id=UPSCALE_REPO_ID,
                filename=UPSCALE_REMOTE_FILE,
                revision=UPSCALE_REVISION,
                local_dir=str(self.weights_dir / "latent_upscale_models"),
            )
        if not upscaler_path.is_file():
            raise RuntimeError(f"Downloaded H3 latent upscaler is missing: {upscaler_path}")
        digest = hashlib.sha256()
        with upscaler_path.open("rb") as checkpoint:
            for block in iter(lambda: checkpoint.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != UPSCALE_SHA256:
            raise RuntimeError(
                f"H3 latent upscaler checksum mismatch for {upscaler_path}."
            )
        paths["loras"] = self.weights_dir / "loras"
        return paths

    def _server_command(self, server_path, port, paths):
        command = [
            server_path, "--listen-port", str(port),
            "--model-dir", str(self.weights_dir),
            "--diffusion-model", str(paths["diffusion_model"]),
            "--llm", str(paths["text_encoder"]),
            "--llm_vision", str(paths["vision_projector"]),
            "--embeddings-connectors", str(paths["connector"]),
            "--vae", str(paths["vae"]), "--audio-vae", str(paths["audio_vae"]),
            "--lora-model-dir", str(paths["loras"]), "--lora-apply-mode", "forward",
            "--offload-to-cpu", "--mmap", "--max-vram", "-2",
        ]
        if self.low_memory:
            command[-1] = "8"
            command += [
                "--segmented-compute", "on", "--max-ram", "12",
                "--model-args", "minimax_h3_attn_chunk_budget=0.25",
                "--backend", "vae=cpu",
                "--weight-residency-ttl", "0",
            ]
        return command

    def _server_env(self):
        return {
            "CUDA_CACHE_PATH": str(self.weights_dir / "cuda-cache"),
            "CUDA_CACHE_MAXSIZE": str(4 * 1024**3),
            **os.environ,
        }


def _dimensions(width, height, pixel_budget=384 * 672):
    scale = min(1.0, math.sqrt(pixel_budget / (width * height)))
    return max(64, round(width * scale / 32) * 32), max(64, round(height * scale / 32) * 32)


def _render_dgl_source(
    *, frames, seed,
    upscale_latent_width, upscale_latent_height,
):
    source = WORKFLOW_PATH.read_text(encoding="utf-8")

    def dgl_string(value):
        return json.dumps(value)[1:-1]

    replacements = {
        "__VAE__": dgl_string(ASSETS["vae"]),
        "__LATENT_UPSCALER__": dgl_string(ASSETS["latent_upscaler"]),
        "__FRAMES__": str(frames),
        "__SEED__": str(seed),
        "__UPSCALE_LATENT_WIDTH__": str(upscale_latent_width),
        "__UPSCALE_LATENT_HEIGHT__": str(upscale_latent_height),
    }
    for placeholder, value in replacements.items():
        source = source.replace(placeholder, value)
    if any(placeholder in source for placeholder in replacements):
        raise RuntimeError(f"Unresolved parameter in H3 DGL workflow: {WORKFLOW_PATH}")
    return source


def _video_duration(video, fallback):
    duration_ts = video.get("duration_ts")
    time_base = video.get("time_base")
    if duration_ts not in (None, "", "N/A") and time_base not in (None, "", "N/A"):
        try:
            duration = Fraction(int(duration_ts)) * Fraction(time_base)
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError("Invalid video stream duration metadata.") from error
        if duration > 0:
            return duration
    return Fraction(str(fallback))


def _duration_frame_count(duration, fps):
    frames = duration * fps
    if frames <= 0:
        raise ValueError("H3 head swap requires a positive video frame count.")
    return (frames.numerator + frames.denominator - 1) // frames.denominator


def _run(command):
    if command[0] == "ffmpeg":
        command = command[:1] + ["-hide_banner", "-loglevel", "error", "-nostdin", "-y"] + command[1:]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed: {result.stderr.strip()}")
    return result.stdout


def _probe(path):
    return json.loads(_run([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)
    ]))
