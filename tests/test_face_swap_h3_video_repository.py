import base64
import shutil
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

import face_swap.repositories.minimax_h3_gguf_q4_k_m_local_video_swap_repository as h3
from face_swap.models.face_swap_video_model import FaceSwapVideoModel
from face_swap.services.face_swap_video_service import FaceSwapVideoService


def test_h3_model_selects_h3_repository():
    service = FaceSwapVideoService(model=FaceSwapVideoModel.MINIMAX_H3_GGUF_Q4_K_M_LOCAL)
    assert isinstance(service.model_repository, h3.MinimaxH3GgufQ4KmLocalVideoSwapRepository)


def test_h3_missing_weights_fail_explicitly(tmp_path):
    repository = h3.MinimaxH3GgufQ4KmLocalVideoSwapRepository()
    repository.weights_dir = tmp_path
    with pytest.raises(RuntimeError, match="Missing H3 model files"):
        repository._download_model_files()


def test_h3_low_memory_profile(monkeypatch):
    monkeypatch.setenv("FACE_SWAP_H3_LOW_MEMORY", "1")
    repository = h3.MinimaxH3GgufQ4KmLocalVideoSwapRepository()
    assert repository.max_chunk_frames == 73
    assert h3._dimensions(672, 384, repository.pixel_budget) == (256, 160)
    assert h3._dimensions(1280, 800, h3.UPSCALE_PIXEL_BUDGET) == (1280, 800)
    paths = {key: Path(path) for key, path in h3.ASSETS.items()}
    paths["loras"] = Path("loras")
    command = repository._server_command("sd-server", 1235, paths)
    assert command[command.index("--max-vram") + 1] == "8"
    assert command[command.index("--segmented-compute") + 1] == "on"
    assert command[command.index("--max-ram") + 1] == "12"
    assert command[command.index("--model-args") + 1] == "minimax_h3_attn_chunk_budget=0.25"
    assert command[command.index("--backend") + 1] == "vae=cpu"
    assert command[command.index("--weight-residency-ttl") + 1] == "0"


def test_h3_invalid_memory_profile_fails(monkeypatch):
    monkeypatch.setenv("FACE_SWAP_H3_LOW_MEMORY", "yes")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        h3.MinimaxH3GgufQ4KmLocalVideoSwapRepository()


@pytest.mark.parametrize("frames,requested", [(345, 345), (24, 39), (3, 5)])
def test_h3_generates_then_learned_upscales_video(tmp_path, frames, requested):
    repository = h3.MinimaxH3GgufQ4KmLocalVideoSwapRepository(server_url="http://h3")
    repository._session = Mock()
    generation_response, upscale_response = Mock(), Mock()
    generation_response.json.return_value = {"id": "generation"}
    upscale_response.json.return_value = {"id": "upscale"}
    repository._session.post.side_effect = [generation_response, upscale_response]
    repository._session.get.side_effect = [
        Mock(json=Mock(return_value={
            "status": "completed",
            "result": {
                "mime_type": "video/mp4",
                "b64_json": base64.b64encode(b"generated").decode(),
            },
        })),
        Mock(json=Mock(return_value={
        "status": "completed",
        "result": {"media": [{
            "name": "result",
            "mime_type": "video/mp4",
            "b64_json": base64.b64encode(b"upscaled").decode(),
        }]},
        })),
    ]
    target, output = tmp_path / "target.avi", tmp_path / "output.mp4"
    target.write_bytes(b"target")

    repository._generate_chunk(
        Image.new("RGB", (64, 64)), target, output, 672, 384, frames, 1024, 576
    )

    generation_url, upscale_url = (
        call.args[0] for call in repository._session.post.call_args_list
    )
    generation_payload = repository._session.post.call_args_list[0].kwargs["json"]
    upscale_payload = repository._session.post.call_args_list[1].kwargs["json"]
    assert generation_url == "http://h3/sdcpp/v1/vid_gen"
    assert upscale_url == "http://h3/sdcpp/v1/dgl/jobs"
    assert generation_payload["video_frames"] == requested
    assert base64.b64decode(generation_payload["ref_videos"][0]) == b"target"
    assert generation_payload["lora"][0]["multiplier"] == 1.0
    assert "__" not in upscale_payload["source"]
    assert base64.b64decode(
        upscale_payload["inputs"]["generated_video_data"]["value"]
    ) == b"generated"
    assert output.read_bytes() == b"upscaled"


@pytest.mark.parametrize("timeout", ["0", "-1", "invalid"])
def test_h3_invalid_timeout_does_not_submit_job(tmp_path, monkeypatch, timeout):
    repository = h3.MinimaxH3GgufQ4KmLocalVideoSwapRepository(server_url="http://h3")
    repository._session = Mock()
    monkeypatch.setenv("FACE_SWAP_H3_CHUNK_TIMEOUT", timeout)
    with pytest.raises(ValueError):
        repository._generate_chunk(
            Image.new("RGB", (64, 64)), tmp_path / "target.avi",
            tmp_path / "output.mp4", 64, 64, 5, 64, 64,
        )
    repository._session.post.assert_not_called()


@pytest.mark.parametrize("frames", [0, -1, 346, 360])
def test_h3_rejects_frames_that_cannot_fit_native_chunk_limit(tmp_path, frames):
    repository = h3.MinimaxH3GgufQ4KmLocalVideoSwapRepository(server_url="http://h3")
    repository._session = Mock()
    with pytest.raises(ValueError, match="15-second limit"):
        repository._generate_chunk(
            Image.new("RGB", (64, 64)), tmp_path / "target.avi",
            tmp_path / "output.mp4", 64, 64, frames, 64, 64,
        )
    repository._session.post.assert_not_called()


def test_h3_timeout_cancels_generation(tmp_path, monkeypatch):
    repository = h3.MinimaxH3GgufQ4KmLocalVideoSwapRepository(server_url="http://h3")
    repository._session = Mock()
    repository._session.post.return_value.json.return_value = {"id": "job"}
    monkeypatch.setenv("FACE_SWAP_H3_CHUNK_TIMEOUT", "1")
    monkeypatch.setattr(h3.time, "monotonic", Mock(side_effect=[0, 2]))
    target = tmp_path / "target.avi"
    target.write_bytes(b"target")
    with pytest.raises(TimeoutError, match="was cancelled"):
        repository._generate_chunk(
            Image.new("RGB", (64, 64)), target, tmp_path / "output.mp4", 64, 64, 5, 64, 64,
        )
    assert repository._session.post.call_args.args[0] == "http://h3/sdcpp/v1/jobs/job/cancel"
    assert not (tmp_path / "output.mp4").exists()


def test_h3_submission_surfaces_native_dgl_validation_error(tmp_path):
    repository = h3.MinimaxH3GgufQ4KmLocalVideoSwapRepository(server_url="http://h3")
    repository._session = Mock()
    accepted, rejected = Mock(), Mock()
    accepted.json.return_value = {"id": "generation"}
    repository._session.post.side_effect = [accepted, rejected]
    rejected.ok = False
    rejected.status_code = 400
    rejected.text = '{"error":"invalid upscaler DGL source"}'
    rejected.reason = "Bad Request"
    repository._session.get.return_value.json.return_value = {
        "status": "completed",
        "result": {
            "mime_type": "video/mp4",
            "b64_json": base64.b64encode(b"generated").decode(),
        },
    }
    target = tmp_path / "target.avi"
    target.write_bytes(b"target")
    with pytest.raises(RuntimeError, match="invalid upscaler DGL source"):
        repository._generate_chunk(
            Image.new("RGB", (64, 64)), target, tmp_path / "output.mp4",
            64, 64, 5, 64, 64,
        )


@pytest.mark.parametrize("job", [
    {"status": "failed", "error": {"message": "model failed"}},
    {"status": "cancelled"},
    {"status": "completed", "result": {"mime_type": "image/png", "b64_json": "abcd"}},
    {"status": "completed", "result": {"mime_type": "video/mp4"}},
])
def test_h3_failed_or_invalid_result_is_not_saved(tmp_path, job):
    repository = h3.MinimaxH3GgufQ4KmLocalVideoSwapRepository(server_url="http://h3")
    repository._session = Mock()
    repository._session.post.return_value.json.return_value = {"id": "job"}
    repository._session.get.return_value.json.return_value = job
    target, output = tmp_path / "target.avi", tmp_path / "output.mp4"
    target.write_bytes(b"target")
    with pytest.raises(RuntimeError):
        repository._generate_chunk(
            Image.new("RGB", (64, 64)), target, output, 64, 64, 5, 64, 64
        )
    assert not output.exists()


@pytest.mark.parametrize("duration,expected_frames", [
    (1, [24]), (15, [345, 15]), (15.125, [345, 18]), (30.125, [345, 345, 33]),
])
@pytest.mark.parametrize("audio", [False, True])
@pytest.mark.parametrize("low_memory", [False, True])
def test_h3_chunks_concat_preserve_duration_and_audio(tmp_path, monkeypatch, duration, expected_frames, audio, low_memory):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg is required for video integration tests")
    target = tmp_path / "target.mp4"
    command = ["ffmpeg", "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=24"]
    if audio:
        command += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"]
    command += ["-t", str(duration), "-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        command += ["-c:a", "aac"]
    h3._run(command + [str(target)])
    reference = BytesIO()
    Image.new("RGB", (64, 64)).save(reference, format="PNG")
    monkeypatch.setenv("FACE_SWAP_H3_LOW_MEMORY", "1" if low_memory else "0")
    repository = h3.MinimaxH3GgufQ4KmLocalVideoSwapRepository(server_url="http://h3")
    if low_memory:
        total = int(duration * 24)
        expected_frames = [min(73, total - start) for start in range(0, total, 73)]
    frames = []

    def generate(_reference, source, output, _width, _height, count, _upscale_width, _upscale_height):
        frames.append(count)
        shutil.copyfile(source, output)

    monkeypatch.setattr(repository, "_generate_chunk", generate)
    progress = []
    output = Path(repository.swap_video(
        reference.getvalue(), str(target), lambda current, total: progress.append((current, total))
    ))
    try:
        result = h3._probe(output)
        assert frames == expected_frames
        assert max(frames) <= repository.max_chunk_frames
        assert all((5 + 17 * max(0, (count - 5 + 16) // 17)) / h3.FPS <= 15 for count in frames)
        assert abs(float(result["format"]["duration"]) - duration) <= 2 / 24
        assert any(s["codec_type"] == "audio" for s in result["streams"]) == audio
        assert progress[-1] == (len(frames) + 1, len(frames) + 1)
    finally:
        output.unlink()


def test_h3_failed_generation_removes_temporary_output(tmp_path, monkeypatch):
    repository = h3.MinimaxH3GgufQ4KmLocalVideoSwapRepository(server_url="http://h3")
    metadata = {"streams": [{"codec_type": "video", "width": 64, "height": 64}], "format": {"duration": "1"}}
    monkeypatch.setattr(h3, "_probe", lambda path: metadata)
    monkeypatch.setattr(h3, "_run", lambda command: "")
    original = h3.tempfile.mkstemp
    monkeypatch.setattr(h3.tempfile, "mkstemp", lambda **kw: original(dir=tmp_path, prefix="failed", suffix=".mp4"))
    monkeypatch.setattr(repository, "_generate_chunk", Mock(side_effect=RuntimeError("generation failed")))
    reference = BytesIO()
    Image.new("RGB", (64, 64)).save(reference, format="PNG")
    with pytest.raises(RuntimeError, match="generation failed"):
        repository.swap_video(reference.getvalue(), "target.mp4")
    assert not list(tmp_path.glob("failed*.mp4"))


@pytest.mark.parametrize(
    "video,fallback,expected",
    [
        ({"duration_ts": "7", "time_base": "1/24"}, 1, 7),
        ({"duration_ts": "720720", "time_base": "1/24000"}, 2, 721),
        ({}, 1, 24),
        ({"duration_ts": "N/A", "time_base": "N/A"}, 1, 24),
    ],
)
def test_h3_duration_uses_exact_stream_timing(video, fallback, expected):
    duration = h3._video_duration(video, fallback)
    assert h3._duration_frame_count(duration, h3.FPS) == expected


def test_h3_dgl_template_renders_paths_and_upscale_target():
    source = h3._render_dgl_source(
        frames=22, seed=42, upscale_latent_width=80, upscale_latent_height=50,
    )
    assert "__" not in source
    assert "generated_video_data" in source
    assert "80" in source and "50" in source
    assert "42" in source and "22" in source
    assert h3.ASSETS["latent_upscaler"] in source
    assert 'load_vae(\n        "vae/' in source
    assert "upscale_latent(" in source
