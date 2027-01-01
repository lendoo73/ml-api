import os
import subprocess
from pathlib import Path

from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES


def test_gitignore_excludes_downloadable_weights_but_not_custom_weights():
    official = {
        os.path.join("weights", "object-detection", name)
        for name in GITHUB_ASSETS_NAMES
        if name.endswith((".pt", ".onnx", ".ts"))
    }
    official.update(
        {
            "yolo26x-depth.pt",
            os.path.join(
                "weights", "face-swap", "qwen-image-2.1-bf16-local",
                "models--Qwen--Qwen-Image-2.1", "blobs", "checkpoint",
            ),
            os.path.join(
                "weights", "face-swap", "qwen-image-2.1-gguf-q3-k-xl-local",
                "diffusion_models", "qwen-image-2.1-Q3_K_XL.gguf",
            ),
            os.path.join(
                "weights", "face-swap", "qwen-image-edit-2509-gguf-q4-k-m-local",
                "diffusion_models", "Qwen-Image-Edit-2509-Q4_K_M.gguf",
            ),
            *(
                os.path.join(
                    "weights", "face-swap",
                    "qwen-image-edit-2509-gguf-q4-k-m-local", directory, filename,
                )
                for directory, filename in (
                    ("text_encoders", "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"),
                    ("text_encoders", "mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf"),
                    ("vae", "qwen_image_vae.safetensors"),
                    ("loras", "bfs_head_v3_qwen_image_edit_2509.safetensors"),
                    ("loras", "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors"),
                    ("cuda-cache", "kernel.bin"),
                )
            ),
            os.path.join(
                "deploy", "cloudflare", "model_weights", "face-swap", "facefusion",
                ".assets", "models", "inswapper_128.onnx",
            ),
        }
    )
    custom = {
        ".gitattributes",
        "custom.pt",
        os.path.join("weights", "object-detection", "yolo26x_face_mask_detect.pt"),
        os.path.join("weights", "object-detection", "yolo26x_knife-detect.pt"),
        os.path.join("weights", "object-detection", "yolo26x-reid-custom.onnx"),
        os.path.join("weights", "classification", "yolo26x_chest_xray-cls.pt"),
        os.path.join("weights", "instance_segmentation", "yolo26x-brain_tumor-instance-segmentation.pt"),
        os.path.join("weights", "oriented-bounding-box", "yolo11l_car_parking_lot.pt"),
        os.path.join("deploy", "cloudflare", "model_weights", "object-detection", "custom.pt"),
        os.path.join(
            "deploy", "cloudflare", "model_weights", "face-swap", "facefusion",
            ".assets", "models", "custom.onnx",
        ),
    }
    paths = sorted(official | custom)
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "-z", "--stdin"],
        cwd=Path(__file__).resolve().parents[1],
        input=("\0".join(paths) + "\0").encode(),
        capture_output=True,
        check=False,
    )
    assert result.returncode in (0, 1), result.stderr.decode(errors="replace")
    ignored = set(result.stdout.decode().rstrip("\0").split("\0"))
    assert official <= ignored
    assert custom.isdisjoint(ignored)


def test_git_lfs_tracks_custom_checkpoints_not_official_models():
    custom = [
        os.path.join("weights", "classification", "yolo26x_chest_xray-cls.pt"),
        os.path.join("weights", "object-detection", "yolo26x_face_mask_detect.pt"),
        os.path.join("weights", "oriented-bounding-box", "yolo11l_car_parking_lot.pt"),
    ]
    official = [
        os.path.join("weights", "object-detection", "yolo26x.pt"),
        os.path.join("weights", "semantic-segmentation", "yolo26x-sem.pt"),
    ]
    paths = custom + official
    result = subprocess.run(
        ["git", "check-attr", "-z", "--stdin", "filter"],
        cwd=Path(__file__).resolve().parents[1],
        input=("\0".join(paths) + "\0").encode(),
        capture_output=True,
        check=True,
    )
    fields = result.stdout.decode().rstrip("\0").split("\0")
    filters = {fields[i]: fields[i + 2] for i in range(0, len(fields), 3)}
    assert all(filters[path] == "lfs" for path in custom)
    assert all(filters[path] == "unspecified" for path in official)
