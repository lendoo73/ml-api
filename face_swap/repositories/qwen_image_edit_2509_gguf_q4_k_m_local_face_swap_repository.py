import math
import os
from pathlib import Path

from PIL import Image

from face_swap.repositories.qwen_image_21_gguf_q3_k_xl_local_face_swap_repository import (
    QwenImage21GgufQ3KxlLocalFaceSwapRepository,
    _encode_png,
)
from utils.model_weights import model_weights_dir

WEIGHTS_DIR = model_weights_dir(
    "face-swap",
    "qwen-image-edit-2509-gguf-q4-k-m-local",
)
DIFFUSION_MODEL_ID = "QuantStack/Qwen-Image-Edit-2509-GGUF"
DIFFUSION_MODEL_FILE = "Qwen-Image-Edit-2509-Q4_K_M.gguf"
TEXT_ENCODER_ID = "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF"
TEXT_ENCODER_FILE = "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
VISION_PROJECTOR_FILE = "mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf"
VAE_ID = "Comfy-Org/Qwen-Image_ComfyUI"
VAE_FILE = "qwen_image_vae.safetensors"
BFS_ID = "Alissonerdx/BFS-Best-Face-Swap"
BFS_FILE = "bfs_head_v3_qwen_image_edit_2509.safetensors"
LIGHTNING_ID = "lightx2v/Qwen-Image-Lightning"
LIGHTNING_FILE = "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors"
SERVER_URL_ENV = "FACE_SWAP_QWEN_EDIT_SD_CPP_URL"
OUTPUT_PIXEL_BUDGET = 512 * 1024
PROMPT = (
    "head_swap: Use Picture 1 as the base. Preserve the selected person's facial "
    "expression, head pose, and gaze from Picture 1 as the highest priority. Adapt "
    "Picture 2's eye features to match Picture 1's original expression, gaze, and "
    "head pose. Do not copy the expression from Picture 2.\n\n"
    "If Picture 1 contains more than one face, swap the female face. If it contains "
    "more than one female face, swap only ONE and leave all other faces unchanged.\n\n"
    "Transfer the selected person's identity, facial features, hair, and head shape "
    "from Picture 2 onto the selected face in Picture 1, adapting them to Picture 1's "
    "expression, gaze, and head angle. Preserve Picture 1's body, clothing, pose, "
    "background, composition, and camera. Blend the result naturally, matching "
    "proportions, perspective, skin tones, and lighting."
)


class QwenImageEdit2509GgufQ4KmLocalFaceSwapRepository(
    QwenImage21GgufQ3KxlLocalFaceSwapRepository
):
    """Head swap with Qwen-Image-Edit-2509, Lightning 4-step and BFS head LoRAs."""

    server_url_env = SERVER_URL_ENV
    weights_dir = WEIGHTS_DIR

    def _payload(self, target: Image.Image, reference: Image.Image) -> dict:
        width, height = _output_dimensions(target.width, target.height)
        return {
            "prompt": PROMPT,
            "width": width,
            "height": height,
            # Full-size references multiply the token count and overflow 16 GB VRAM.
            "ref_images": [
                _encode_png(target.resize((width, height), Image.Resampling.LANCZOS)),
                _encode_png(_downscale(reference)),
            ],
            "sample_params": {
                "sample_method": "euler",
                "scheduler": "simple",
                "sample_steps": 4,
                "flow_shift": 3.0,
                "guidance": {"txt_cfg": 1.0},
            },
            "lora": [
                {"path": LIGHTNING_FILE, "multiplier": 0.65, "is_high_noise": False},
                {"path": BFS_FILE, "multiplier": 1.0, "is_high_noise": False},
            ],
            "output_format": "png",
        }

    def _download_model_files(self) -> dict[str, Path]:
        return _download_model_files()

    def _server_command(
        self, server_path: str, port: int, paths: dict[str, Path]
    ) -> list[str]:
        return [
            server_path,
            "--listen-port",
            str(port),
            "--diffusion-model",
            str(paths["diffusion_model"]),
            "--vae",
            str(paths["vae"]),
            "--llm",
            str(paths["text_encoder"]),
            "--llm_vision",
            str(paths["vision_projector"]),
            "--lora-model-dir",
            str(paths["loras"]),
            "--lora-apply-mode",
            "at_runtime",
            "--offload-to-cpu",
            "--mmap",
            # WSL2 does not see VRAM used by the Windows desktop.
            "--max-vram",
            "-2",
        ]

    def _server_env(self) -> dict[str, str]:
        # CUDA compiles kernels at runtime for newer GPUs; without a persistent
        # cache every new container spends several minutes recompiling them.
        return {
            "CUDA_CACHE_PATH": str(self.weights_dir / "cuda-cache"),
            "CUDA_CACHE_MAXSIZE": str(4 * 1024**3),
            **os.environ,
        }


def _download_model_files() -> dict[str, Path]:
    lora_dir = WEIGHTS_DIR / "loras"
    text_encoder_dir = WEIGHTS_DIR / "text_encoders"
    assets = {
        "diffusion_model": (
            DIFFUSION_MODEL_ID,
            DIFFUSION_MODEL_FILE,
            WEIGHTS_DIR / "diffusion_models" / DIFFUSION_MODEL_FILE,
        ),
        "text_encoder": (
            TEXT_ENCODER_ID,
            TEXT_ENCODER_FILE,
            text_encoder_dir / TEXT_ENCODER_FILE,
        ),
        "vision_projector": (
            TEXT_ENCODER_ID,
            VISION_PROJECTOR_FILE,
            text_encoder_dir / VISION_PROJECTOR_FILE,
        ),
        "vae": (
            VAE_ID,
            f"split_files/vae/{VAE_FILE}",
            WEIGHTS_DIR / "vae" / VAE_FILE,
        ),
        "bfs_lora": (BFS_ID, BFS_FILE, lora_dir / BFS_FILE),
        "lightning_lora": (
            LIGHTNING_ID,
            f"Qwen-Image-Edit-2509/{LIGHTNING_FILE}",
            lora_dir / LIGHTNING_FILE,
        ),
    }
    missing = [asset for asset in assets.values() if not asset[2].is_file()]
    if missing:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as error:
            raise RuntimeError(
                "Downloading the Qwen-Image-Edit-2509 face-swap model requires "
                "huggingface_hub."
            ) from error
        for repo_id, filename, path in missing:
            path.parent.mkdir(parents=True, exist_ok=True)
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(path.parent),
            )
            if not path.is_file():
                os.replace(downloaded, path)
    paths = {name: asset[2] for name, asset in assets.items()}
    paths["loras"] = lora_dir
    return paths


def _downscale(image: Image.Image) -> Image.Image:
    if image.width * image.height <= OUTPUT_PIXEL_BUDGET:
        return image
    return image.resize(
        _output_dimensions(image.width, image.height), Image.Resampling.LANCZOS
    )


def _output_dimensions(width: int, height: int) -> tuple[int, int]:
    scale = math.sqrt(OUTPUT_PIXEL_BUDGET / (width * height))
    return (
        max(32, round(width * scale / 32) * 32),
        max(32, round(height * scale / 32) * 32),
    )
