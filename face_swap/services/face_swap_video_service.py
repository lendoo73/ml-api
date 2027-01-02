from face_swap.repositories.face_swap_video_worker_repository import (
    FaceSwapVideoWorkerRepository,
)
from face_swap.models.face_swap_video_model import FaceSwapVideoModel
from face_swap.repositories.minimax_h3_gguf_q4_k_m_local_video_swap_repository import (
    MinimaxH3GgufQ4KmLocalVideoSwapRepository,
)


class FaceSwapVideoService:
    def __init__(self, model_repository=None, model=FaceSwapVideoModel.FACEFUSION_3_9_2_LOCAL):
        factories = {
            FaceSwapVideoModel.FACEFUSION_3_9_2_LOCAL: FaceSwapVideoWorkerRepository,
            FaceSwapVideoModel.MINIMAX_H3_GGUF_Q4_K_M_LOCAL: MinimaxH3GgufQ4KmLocalVideoSwapRepository,
        }
        self.model_repository = (
            model_repository if model_repository is not None
            else factories[FaceSwapVideoModel(model)]()
        )
        self.queue_group = (
            "minimax-h3"
            if isinstance(self.model_repository, MinimaxH3GgufQ4KmLocalVideoSwapRepository)
            else None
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
