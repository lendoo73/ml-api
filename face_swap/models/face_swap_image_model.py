from enum import Enum


class FaceSwapImageModel(str, Enum):
    QWEN_IMAGE_21_BF16_LOCAL = "qwen-image-2.1-bf16-local"
    QWEN_IMAGE_21_GGUF_Q3_K_XL_LOCAL = "qwen-image-2.1-gguf-q3-k-xl-local"
    QWEN_IMAGE_21_HUGGINGFACE_SPACE = "qwen-image-2.1-huggingface-space"
    QWEN_IMAGE_EDIT_2509_GGUF_Q4_K_M_LOCAL = "qwen-image-edit-2509-gguf-q4-k-m-local"
    FACEFUSION_3_9_2_LOCAL = "facefusion-3.9.2-local"
