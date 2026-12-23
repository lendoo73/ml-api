import tempfile
from typing import Iterator, Literal

import cv2
import numpy as np
from ultralytics import YOLO

from semantic_segmentation.models.entities.semantic_segmentation import SemanticSegmentation
from utils.model_weights import model_weights_dir


SemanticSegmentationModel = Literal[
    "yolo26n-sem",
    "yolo26s-sem",
    "yolo26m-sem",
    "yolo26l-sem",
    "yolo26x-sem",
    "yolo26n-sem-ade20k",
    "yolo26s-sem-ade20k",
    "yolo26m-sem-ade20k",
    "yolo26l-sem-ade20k",
    "yolo26x-sem-ade20k",
]
MODEL_WEIGHT_NAMES = {
    "yolo26n-sem": "yolo26n-sem.pt",
    "yolo26s-sem": "yolo26s-sem.pt",
    "yolo26m-sem": "yolo26m-sem.pt",
    "yolo26l-sem": "yolo26l-sem.pt",
    "yolo26x-sem": "yolo26x-sem.pt",
    "yolo26n-sem-ade20k": "yolo26n-sem-ade20k.pt",
    "yolo26s-sem-ade20k": "yolo26s-sem-ade20k.pt",
    "yolo26m-sem-ade20k": "yolo26m-sem-ade20k.pt",
    "yolo26l-sem-ade20k": "yolo26l-sem-ade20k.pt",
    "yolo26x-sem-ade20k": "yolo26x-sem-ade20k.pt",
}


class YoloSemanticSegmentationModelRepository:
    def __init__(self, model: SemanticSegmentationModel = "yolo26x-sem"):
        self._model_path = str(model_weights_dir("semantic-segmentation") / MODEL_WEIGHT_NAMES[model])
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = YOLO(self._model_path)
        return self._model

    def predict(self, source, conf=0.5) -> list[SemanticSegmentation]:
        results = self.model.predict(source=source, conf=conf, verbose=False)
        return [self._semantic_result(result) for result in results]

    def predict_annotated_image(self, source, plot_options=None, conf=0.5) -> bytes:
        result = self.model.predict(source=source, conf=conf, verbose=False)[0]
        success, encoded = cv2.imencode(".jpg", result.plot(**(plot_options or {})))
        if not success:
            raise RuntimeError("Could not encode semantic segmentation overlay.")
        return encoded.tobytes()

    def predict_class_map(self, source, conf=0.5) -> tuple[SemanticSegmentation, bytes]:
        result = self.model.predict(source=source, conf=conf, verbose=False)[0]
        prediction = self._semantic_result(result)
        return prediction, self._encode_class_map(prediction)

    def predict_class_map_bytes(self, source_bytes, conf=0.5):
        frame = cv2.imdecode(np.frombuffer(source_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid image frame")
        return self.predict_class_map(frame, conf)

    def predict_video(self, source, conf=0.5, progress_callback=None) -> list[dict]:
        capture = cv2.VideoCapture(source)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        capture.release()
        frames = []
        for index, result in enumerate(
            self.model.predict(source=source, conf=conf, stream=True, verbose=False)
        ):
            if progress_callback:
                progress_callback(index + 1, total_frames)
            frames.append({
                "frame_index": index,
                "semantic_segmentation": self._semantic_result(result).model_dump(),
            })
        return frames

    def predict_video_class_maps(
        self, source, conf=0.5
    ) -> Iterator[dict]:
        capture = cv2.VideoCapture(source)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        capture.release()

        for index, result in enumerate(
            self.model.predict(source=source, conf=conf, stream=True, verbose=False)
        ):
            prediction = self._semantic_result(result)
            class_map = np.asarray(prediction.class_map)
            yield {
                "frame_index": index,
                "width": prediction.width,
                "height": prediction.height,
                "class_names": prediction.class_names,
                "class_ids": np.unique(class_map).astype(int).tolist(),
                "progress": (
                    min(99, round((index + 1) * 100 / total_frames))
                    if total_frames
                    else 0
                ),
                "mask_png": self._encode_class_map(prediction),
            }

    def predict_annotated_video(
        self, source, plot_options=None, conf=0.5, progress_callback=None
    ) -> str:
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise ValueError("Could not open video source.")
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        output = tempfile.NamedTemporaryFile(prefix="semantic_segmentation_", suffix=".mp4", delete=False)
        output_path = output.name
        output.close()
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        try:
            frame_index = 0
            while True:
                success, frame = capture.read()
                if not success:
                    break
                result = self.model.predict(source=frame, conf=conf, verbose=False)[0]
                writer.write(result.plot(**(plot_options or {})))
                frame_index += 1
                if progress_callback:
                    progress_callback(frame_index, total_frames)
        finally:
            capture.release()
            writer.release()
        return output_path

    @staticmethod
    def _semantic_result(result) -> SemanticSegmentation:
        semantic_mask = result.semantic_mask
        if semantic_mask is None:
            raise RuntimeError("The selected model did not return a semantic class map.")
        mask_data = semantic_mask.data
        if hasattr(mask_data, "cpu"):
            mask_data = mask_data.cpu().numpy()
        class_map = np.asarray(mask_data)
        if class_map.ndim == 3 and class_map.shape[0] == 1:
            class_map = class_map[0]
        if class_map.ndim != 2:
            raise RuntimeError("Semantic class map must be a two-dimensional array.")
        return SemanticSegmentation(
            width=int(class_map.shape[1]),
            height=int(class_map.shape[0]),
            class_map=class_map.astype(np.int64).tolist(),
            class_names={int(class_id): str(name) for class_id, name in result.names.items()},
        )

    @staticmethod
    def _encode_class_map(prediction: SemanticSegmentation) -> bytes:
        class_map = np.asarray(prediction.class_map)
        if class_map.size == 0 or class_map.min() < 0 or class_map.max() > 255:
            raise ValueError("Semantic class IDs must fit in an 8-bit lossless PNG.")

        success, encoded = cv2.imencode(
            ".png",
            class_map.astype(np.uint8),
            [cv2.IMWRITE_PNG_COMPRESSION, 1],
        )
        if not success:
            raise RuntimeError("Could not encode semantic class map.")
        return encoded.tobytes()
