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

from semantic_segmentation.models.dtos.semantic_segmentation_dto import SemanticSegmentationDto
from semantic_segmentation.repositories.yolo_semantic_segmentation_model_repository import (
    SemanticSegmentationModel,
)
from semantic_segmentation.services.semantic_segmentation_service import SemanticSegmentationService
from services.video_job_manager import video_job_manager
from utils.video import save_uploadfile_to_temp


router = APIRouter(prefix="/semantic_segmentation", tags=["semantic segmentation"])
SemanticImageOutput = Literal["json", "image", "class_map"]
SemanticVideoOutput = Literal["json", "video", "class_map"]
SEMANTIC_IMAGE_RESPONSES = {
    200: {
        "description": (
            "Returns JSON for output=json, a rendered JPEG overlay for output=image, "
            "or a lossless grayscale PNG of class IDs for output=class_map."
        ),
        "content": {
            "image/jpeg": {"schema": {"type": "string", "format": "binary"}},
            "image/png": {"schema": {"type": "string", "format": "binary"}},
        },
        "headers": {
            "X-Semantic-Width": {
                "description": "Class-map width in pixels (output=class_map only).",
                "schema": {"type": "integer"},
            },
            "X-Semantic-Height": {
                "description": "Class-map height in pixels (output=class_map only).",
                "schema": {"type": "integer"},
            },
            "X-Semantic-Class-Names": {
                "description": (
                    "Base64-encoded JSON object mapping class IDs to names "
                    "(output=class_map only)."
                ),
                "schema": {"type": "string"},
            },
        },
    },
}


def _class_map_png_response(prediction, png_bytes):
    class_names = base64.b64encode(
        json.dumps(prediction.class_names, ensure_ascii=True).encode("utf-8")
    ).decode("ascii")
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "X-Semantic-Width": str(prediction.width),
            "X-Semantic-Height": str(prediction.height),
            "X-Semantic-Class-Names": class_names,
        },
    )


def _class_map_sse(payload):
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


def _class_map_video_response(video_path, service):
    async def stream_frames():
        frame_count = 0
        try:
            async for frame in service.stream_video_class_maps(video_path):
                payload = {
                    "type": "frame",
                    "frame_index": frame["frame_index"],
                    "width": frame["width"],
                    "height": frame["height"],
                    "class_ids": frame["class_ids"],
                    "progress": frame["progress"],
                    "mask_png": base64.b64encode(frame["mask_png"]).decode("ascii"),
                }
                if frame_count == 0:
                    payload["class_names"] = frame["class_names"]
                yield _class_map_sse(payload)
                frame_count += 1
            yield _class_map_sse({
                "type": "completed",
                "progress": 100,
                "frame_count": frame_count,
            })
        except Exception as error:
            yield _class_map_sse({
                "type": "failed",
                "error": str(error),
            })

    return StreamingResponse(
        stream_frames(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
        background=BackgroundTask(os.remove, video_path),
    )


@lru_cache(maxsize=None)
def _cached_service(model: SemanticSegmentationModel) -> SemanticSegmentationService:
    return SemanticSegmentationService(model)


def get_service(
    model: SemanticSegmentationModel = Query("yolo26x-sem"),
) -> SemanticSegmentationService:
    return _cached_service(model)


@router.post(
    "/predict",
    response_model=list[SemanticSegmentationDto],
    responses=SEMANTIC_IMAGE_RESPONSES,
)
async def predict_from_file(
    source: UploadFile = File(..., description="Image to semantically segment"),
    output: SemanticImageOutput = Query(
        "json",
        description=(
            "Return a JSON class map, rendered JPEG overlay, or lossless grayscale PNG "
            "whose pixel values are semantic class IDs. PNG dimensions and class-name "
            "mapping are provided in X-Semantic-Width, X-Semantic-Height, and "
            "base64-encoded X-Semantic-Class-Names response headers."
        ),
    ),
    service: SemanticSegmentationService = Depends(get_service),
):
    if output == "class_map":
        prediction, png_bytes = await service.predict_class_map_from_file(source)
        return _class_map_png_response(prediction, png_bytes)

    result = await service.predict_image(source, output)
    if output == "image":
        return Response(content=result, media_type="image/jpeg")
    return result


@router.get(
    "/predict",
    response_model=list[SemanticSegmentationDto],
    responses=SEMANTIC_IMAGE_RESPONSES,
)
async def predict_from_url(
    source: AnyUrl,
    output: SemanticImageOutput = Query(
        "json",
        description=(
            "Return a JSON class map, rendered JPEG overlay, or lossless grayscale PNG "
            "whose pixel values are semantic class IDs. PNG dimensions and class-name "
            "mapping are provided in X-Semantic-Width, X-Semantic-Height, and "
            "base64-encoded X-Semantic-Class-Names response headers."
        ),
    ),
    service: SemanticSegmentationService = Depends(get_service),
):
    if output == "class_map":
        prediction, png_bytes = await service.predict_class_map_from_url(str(source))
        return _class_map_png_response(prediction, png_bytes)

    result = await service.predict_url(str(source), output)
    if output == "image":
        return Response(content=result, media_type="image/jpeg")
    return result


@router.post("/predict/video", response_model=dict)
async def predict_from_video(
    source: UploadFile = File(..., description="Video to semantically segment"),
    output: SemanticVideoOutput = Query(
        "json",
        description=(
            "Return a JSON job result, rendered MP4, or incrementally streamed "
            "class-map PNG frames as SSE data events."
        ),
    ),
    service: SemanticSegmentationService = Depends(get_service),
):
    if output == "class_map":
        video_path = await save_uploadfile_to_temp(source)
        return _class_map_video_response(video_path, service)

    if output == "video":
        video_path = await service.predict_annotated_video(source)
        return FileResponse(
            video_path,
            media_type="video/mp4",
            filename="semantic-segmentation.mp4",
            background=BackgroundTask(os.remove, video_path),
        )
    video_path = await save_uploadfile_to_temp(source)
    return {
        "job_id": video_job_manager.submit_path(
            video_path,
            lambda path, progress: service.predict_video_path(path, progress_callback=progress),
        )
    }


@router.get("/predict/video", response_model=dict)
async def predict_from_video_url(
    source: AnyUrl,
    output: SemanticVideoOutput = Query(
        "json",
        description=(
            "Return a JSON job result, rendered MP4, or incrementally streamed "
            "class-map PNG frames as SSE data events."
        ),
    ),
    service: SemanticSegmentationService = Depends(get_service),
):
    if output == "class_map":
        video_path = await service.download_video_for_class_map(str(source))
        return _class_map_video_response(video_path, service)

    if output == "video":
        video_path = await service.predict_video_url(str(source), output)
        return FileResponse(
            video_path,
            media_type="video/mp4",
            filename="semantic-segmentation.mp4",
            background=BackgroundTask(os.remove, video_path),
        )
    return {
        "job_id": video_job_manager.submit(
            lambda progress: service.predict_video_url(
                str(source), output, progress_callback=progress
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
    """For output=class_map, each input frame yields JSON metadata followed by its PNG bytes."""
    await websocket.accept()
    model = websocket.query_params.get("model", "yolo26x-sem")
    output = websocket.query_params.get("output", "json")
    if output not in {"json", "class_map"}:
        await websocket.close(code=1008, reason=f"Unsupported webcam output: {output}")
        return
    try:
        service = _cached_service(model)
    except (KeyError, ValueError):
        await websocket.close(code=1008, reason=f"Unsupported model for webcam: {model}")
        return
    try:
        while True:
            frame = await websocket.receive_bytes()
            if output == "class_map":
                prediction, png_bytes = await service.predict_class_map_from_frame_bytes(frame)
                await websocket.send_json({
                    "type": "class_map",
                    "width": prediction.width,
                    "height": prediction.height,
                    "class_names": prediction.class_names,
                })
                await websocket.send_bytes(png_bytes)
            else:
                predictions = await run_in_threadpool(service.predict_frame_bytes, frame)
                await websocket.send_json([item.model_dump() for item in predictions])
    except WebSocketDisconnect:
        return
