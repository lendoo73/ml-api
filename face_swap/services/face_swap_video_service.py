from face_swap.repositories.face_swap_video_worker_repository import (
    FaceSwapVideoWorkerRepository,
)


class FaceSwapVideoService:
    def __init__(self, model_repository=None):
        self.model_repository = (
            model_repository if model_repository is not None
            else FaceSwapVideoWorkerRepository()
        )

    def swap_video(
        self,
        reference_bytes: bytes,
        video_path: str,
        progress_callback=None,
    ) -> str:
        return self.model_repository.swap_video(
            reference_bytes,
            video_path,
            progress_callback,
        )
