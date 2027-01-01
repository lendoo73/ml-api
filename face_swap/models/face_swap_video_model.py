from enum import Enum


class FaceSwapVideoModel(str, Enum):
    FACEFUSION_3_9_2_LOCAL = "facefusion-3.9.2-local"
    MINIMAX_H3_GGUF_Q4_K_M_LOCAL = "minimax-h3-gguf-q4-k-m-local"


FACEFUSION_3_9_2_LOCAL_VIDEO_MODEL = FaceSwapVideoModel.FACEFUSION_3_9_2_LOCAL
