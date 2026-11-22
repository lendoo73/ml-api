import os
from functools import lru_cache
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
from utils.literals import ImageOutput, VideoOutput
from utils.video import save_uploadfile_to_temp


router = APIRouter(prefix="/semantic_segmentation", tags=["semantic segmentation"])


@lru_cache(maxsize=None)
def _cached_service(model: SemanticSegmentationModel) -> SemanticSegmentationService:
    return SemanticSegmentationService(model)


def get_service(
    model: SemanticSegmentationModel = Query("yolo26x-sem"),
) -> SemanticSegmentationService:
    return _cached_service(model)


@router.post("/predict", response_model=list[SemanticSegmentationDto])
async def predict_from_file(
    source: UploadFile = File(..., description="Image to semantically segment"),
    output: ImageOutput = Query("json", description="Return a dense class map or rendered JPEG overlay."),
    service: SemanticSegmentationService = Depends(get_service),
):
    result = await service.predict_image(source, output)
    if output == "image":
        return Response(content=result, media_type="image/jpeg")
    return result


@router.get("/predict", response_model=list[SemanticSegmentationDto])
async def predict_from_url(
    source: AnyUrl,
    output: ImageOutput = Query("json", description="Return a dense class map or rendered JPEG overlay."),
    service: SemanticSegmentationService = Depends(get_service),
):
    result = await service.predict_url(str(source), output)
    if output == "image":
        return Response(content=result, media_type="image/jpeg")
    return result


@router.post("/predict/video", response_model=dict)
async def predict_from_video(
    source: UploadFile = File(..., description="Video to semantically segment"),
    output: VideoOutput = Query("json"),
    service: SemanticSegmentationService = Depends(get_service),
):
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
    output: VideoOutput = Query("json"),
    service: SemanticSegmentationService = Depends(get_service),
):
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
    await websocket.accept()
    model = websocket.query_params.get("model", "yolo26x-sem")
    try:
        service = _cached_service(model)
    except (KeyError, ValueError):
        await websocket.close(code=1008, reason=f"Unsupported model for webcam: {model}")
        return
    try:
        while True:
            frame = await websocket.receive_bytes()
            predictions = await run_in_threadpool(service.predict_frame_bytes, frame)
            await websocket.send_json([item.model_dump() for item in predictions])
    except WebSocketDisconnect:
        return
