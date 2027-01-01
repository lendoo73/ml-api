from PIL import Image

import face_swap.repositories.qwen_image_21_gguf_q3_k_xl_local_face_swap_repository as base
import face_swap.repositories.qwen_image_edit_2509_gguf_q4_k_m_local_face_swap_repository as edit


def test_qwen_edit_payload_uses_lightning_and_bfs_loras():
    repository = edit.QwenImageEdit2509GgufQ4KmLocalFaceSwapRepository()

    payload = repository._payload(
        Image.new("RGB", (800, 1000)), Image.new("RGB", (64, 64))
    )

    assert (payload["width"], payload["height"]) == (640, 800)
    assert len(payload["ref_images"]) == 2
    assert payload["sample_params"]["sample_steps"] == 4
    assert [(lora["path"], lora["multiplier"]) for lora in payload["lora"]] == [
        (edit.LIGHTNING_FILE, 0.65),
        (edit.BFS_FILE, 1.0),
    ]


def test_qwen_edit_server_keeps_cuda_cache_with_the_weights(monkeypatch, tmp_path):
    monkeypatch.delenv("CUDA_CACHE_PATH", raising=False)
    repository = edit.QwenImageEdit2509GgufQ4KmLocalFaceSwapRepository()
    repository.weights_dir = tmp_path

    assert repository._server_env()["CUDA_CACHE_PATH"] == str(tmp_path / "cuda-cache")


def test_switching_models_stops_the_other_managed_server(monkeypatch, tmp_path):
    started, stopped = [], []

    class Process:
        def __init__(self, command, **kwargs):
            started.append(command)

        def poll(self):
            return None

        def terminate(self):
            stopped.append(True)

        def wait(self, timeout=None):
            return 0

    monkeypatch.delenv(base.SERVER_URL_ENV, raising=False)
    monkeypatch.delenv(edit.SERVER_URL_ENV, raising=False)
    monkeypatch.setattr(base.subprocess, "Popen", Process)
    monkeypatch.setattr(base.atexit, "register", lambda function: None)
    monkeypatch.setattr(base, "_resolve_server_path", lambda: "sd-server")
    for name in ("_SERVER_PROCESS", "_SERVER_URL", "_SERVER_OWNER"):
        monkeypatch.setattr(base, name, None)

    repositories = []
    for repository_class in (
        base.QwenImage21GgufQ3KxlLocalFaceSwapRepository,
        edit.QwenImageEdit2509GgufQ4KmLocalFaceSwapRepository,
    ):
        repository = repository_class()
        repository.weights_dir = tmp_path
        names = (
            "diffusion_model", "vae", "text_encoder", "vision_projector", "loras"
        )
        monkeypatch.setattr(
            repository,
            "_download_model_files",
            lambda: {name: tmp_path / name for name in names},
        )
        monkeypatch.setattr(repository, "_wait_for_server", lambda log_path: None)
        repositories.append(repository)

    repositories[0]._ensure_server()
    repositories[0]._ensure_server()
    assert (len(started), len(stopped)) == (1, 0)

    repositories[1]._ensure_server()
    assert (len(started), len(stopped)) == (2, 1)

    repositories[0]._ensure_server()
    assert (len(started), len(stopped)) == (3, 2)
