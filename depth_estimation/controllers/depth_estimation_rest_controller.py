import base64
import json
import os
from functools import lru_cache
from typing import Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import AnyUrl
from starlette.background import BackgroundTask

from depth_estimation.models.dtos.depth_estimation_dto import DepthEstimationDto
from depth_estimation.services.depth_estimation_service import DepthEstimationService
from services.video_job_manager import video_job_manager
from utils.video import save_uploadfile_to_temp


router = APIRouter(prefix="/depth_estimation", tags=["depth estimation"])
ImageOutput = Literal["json", "image"]
VideoOutput = Literal["json", "video", "depth_map"]
VIDEO_OUTPUT_DESCRIPTION = (
    "Return an asynchronous JSON job, a colorized MP4, or SSE depth-map frames. "
    "For output=depth_map, each frame event contains frame_index, width, height, "
    "progress, and depth_deflate: base64-encoded zlib-compressed row-major "
    "little-endian float32 depth values in meters. A completed event ends the "
    "stream; a failed event contains an error."
)
VIDEO_RESPONSES = {
    200: {
        "description": VIDEO_OUTPUT_DESCRIPTION,
        "content": {
            "text/event-stream": {"schema": {"type": "string"}},
            "video/mp4": {"schema": {"type": "string", "format": "binary"}},
        },
    }
}


def _depth_map_video_response(video_path, service):
    async def stream_frames():
        frame_count = 0
        try:
            async for frame in service.stream_video_depth_maps(video_path):
                payload = {
                    "type": "frame",
                    "frame_index": frame["frame_index"],
                    "width": frame["width"],
                    "height": frame["height"],
                    "progress": frame["progress"],
                    "depth_deflate": base64.b64encode(frame["depth_deflate"]).decode("ascii"),
                }
                yield f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"
                frame_count += 1
            if not frame_count:
                raise ValueError("Video did not contain any depth frames.")
            yield f"data: {json.dumps({'type': 'completed', 'frame_count': frame_count})}\n\n"
        except Exception as error:
            yield f"data: {json.dumps({'type': 'failed', 'error': str(error)})}\n\n"

    return StreamingResponse(
        stream_frames(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        background=BackgroundTask(os.remove, video_path),
    )


@lru_cache(maxsize=1)
def get_service() -> DepthEstimationService:
    return DepthEstimationService()


@router.post("/predict", response_model=list[DepthEstimationDto])
async def predict_from_file(
    source: UploadFile = File(..., description="RGB image for monocular depth estimation"),
    output: ImageOutput = Query(
        "json",
        description="Return per-pixel depth in meters as JSON or a colorized depth overlay as JPEG.",
    ),
    service: DepthEstimationService = Depends(get_service),
):
    result = await service.predict_image(source, output)
    if output == "image":
        return Response(content=result, media_type="image/jpeg")
    return result


@router.get("/predict", response_model=list[DepthEstimationDto])
async def predict_from_url(
    source: AnyUrl,
    output: ImageOutput = Query(
        "json",
        description="Return per-pixel depth in meters as JSON or a colorized depth overlay as JPEG.",
    ),
    service: DepthEstimationService = Depends(get_service),
):
    result = await service.predict_url(str(source), output)
    if output == "image":
        return Response(content=result, media_type="image/jpeg")
    return result


@router.post("/predict/video", response_model=dict, responses=VIDEO_RESPONSES)
async def predict_from_video(
    source: UploadFile = File(..., description="Video for per-frame depth estimation"),
    output: VideoOutput = Query(
        "json",
        description=VIDEO_OUTPUT_DESCRIPTION,
    ),
    service: DepthEstimationService = Depends(get_service),
):
    if output == "depth_map":
        video_path = await save_uploadfile_to_temp(source)
        return _depth_map_video_response(video_path, service)
    if output == "video":
        video_path = await service.predict_annotated_video(source)
        return FileResponse(
            video_path,
            media_type="video/mp4",
            filename="depth-estimation.mp4",
            background=BackgroundTask(os.remove, video_path),
        )

    video_path = await save_uploadfile_to_temp(source)
    return {
        "job_id": video_job_manager.submit_path(
            video_path,
            lambda path, progress: service.predict_video_path(
                path, progress_callback=progress
            ),
        )
    }


@router.get("/predict/video", response_model=dict, responses=VIDEO_RESPONSES)
async def predict_from_video_url(
    source: AnyUrl,
    output: VideoOutput = Query(
        "json",
        description=VIDEO_OUTPUT_DESCRIPTION,
    ),
    service: DepthEstimationService = Depends(get_service),
):
    if output == "depth_map":
        video_path = await service.download_video_for_depth_maps(str(source))
        return _depth_map_video_response(video_path, service)
    if output == "video":
        video_path = await service.predict_video_url(str(source), output="video")
        return FileResponse(
            video_path,
            media_type="video/mp4",
            filename="depth-estimation.mp4",
            background=BackgroundTask(os.remove, video_path),
        )

    return {
        "job_id": video_job_manager.submit(
            lambda progress: service.predict_video_url(
                str(source), progress_callback=progress
            )
        )
    }


@router.get("/predict/video/progress/{job_id}")
async def video_progress(job_id: str):
    if video_job_manager.get(job_id) is None:
        raise HTTPException(status_code=404, detail="Video prediction job was not found.")
    return StreamingResponse(
        video_job_manager.stream(job_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.websocket("/predict/webcam")
async def predict_from_webcam(websocket: WebSocket):
    await websocket.accept()
    service = get_service()
    try:
        while True:
            frame = await websocket.receive_bytes()
            predictions = await run_in_threadpool(service.predict_frame_bytes, frame)
            await websocket.send_json([item.model_dump() for item in predictions])
    except WebSocketDisconnect:
        return
