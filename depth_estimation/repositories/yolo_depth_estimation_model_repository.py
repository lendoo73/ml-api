import os
import tempfile
import threading
import zlib
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from depth_estimation.models.entities.depth_estimation import DepthEstimation
from utils.model_weights import model_weight_path, model_weights_dir


MODEL_WEIGHT_NAME = "yolo26x-depth.pt"
MODEL_IMAGE_SIZE = 768


class YoloDepthEstimationModelRepository:
    def __init__(self, model_path: str | Path | None = None):
        self._model_path = model_weight_path(
            model_path or model_weights_dir("depth-estimation") / MODEL_WEIGHT_NAME,
            "depth-estimation",
        )
        self._thread_models = threading.local()

    @property
    def model(self):
        model = getattr(self._thread_models, "model", None)
        if model is None:
            model = YOLO(self._model_path)
            self._thread_models.model = model
        return model

    def predict(self, source, conf: float = 0.5) -> list[DepthEstimation]:
        result = self._predict_result(source)
        return [self._depth_estimation_from_result(result)]

    def predict_annotated_image(
        self, source, plot_options: dict | None = None, conf: float = 0.5
    ) -> bytes:
        result = self._predict_result(source)
        annotated_image = result.plot(**(plot_options or {}))
        success, encoded_image = cv2.imencode(".jpg", annotated_image)
        if not success:
            raise RuntimeError("Could not encode colorized depth image.")
        return encoded_image.tobytes()

    def predict_video(self, source, conf=0.5, progress_callback=None) -> list[dict]:
        total_frames = self._probe_frame_count(source)
        frames = []
        for frame_index, result in enumerate(
            self.model.predict(
                source=source,
                imgsz=MODEL_IMAGE_SIZE,
                stream=True,
                verbose=False,
            )
        ):
            if progress_callback:
                progress_callback(frame_index + 1, total_frames)
            frames.append({
                "frame_index": frame_index,
                "depth_estimation": self._depth_estimation_from_result(result).model_dump(),
            })
        return frames

    def predict_video_depth_maps(self, source):
        total_frames = self._probe_frame_count(source)
        for index, result in enumerate(
            self.model.predict(
                source=source,
                imgsz=MODEL_IMAGE_SIZE,
                stream=True,
                verbose=False,
            )
        ):
            depth_map = self._depth_array_from_result(result)
            height, width = depth_map.shape
            yield {
                "frame_index": index,
                "width": int(width),
                "height": int(height),
                "depth_deflate": zlib.compress(depth_map.astype("<f4").tobytes(), level=1),
                "progress": min(99, round((index + 1) * 100 / total_frames)) if total_frames else 0,
            }

    def predict_annotated_video(
        self, source, plot_options=None, conf=0.5, progress_callback=None
    ) -> str:
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            capture.release()
            raise ValueError("Could not open video source.")

        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or None

        output = tempfile.NamedTemporaryFile(
            prefix="depth_estimation_",
            suffix=".mp4",
            delete=False,
        )
        output_path = output.name
        output.close()
        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            writer.release()
            os.remove(output_path)
            raise RuntimeError("Could not initialize depth video writer.")

        completed = False
        try:
            frame_index = 0
            while True:
                success, frame = capture.read()
                if not success:
                    break
                result = self._predict_result(frame)
                writer.write(result.plot(**(plot_options or {})))
                frame_index += 1
                if progress_callback:
                    progress_callback(frame_index, total_frames)
            completed = True
        finally:
            capture.release()
            writer.release()
            if not completed:
                os.remove(output_path)

        return output_path

    def _predict_result(self, source):
        results = self.model.predict(
            source=source,
            imgsz=MODEL_IMAGE_SIZE,
            verbose=False,
        )
        if not results:
            raise RuntimeError("The depth model returned no prediction results.")
        return results[0]

    @staticmethod
    def _depth_array_from_result(result):
        depth = getattr(result, "depth", None)
        if depth is None:
            raise RuntimeError("The selected model did not return a depth map.")

        data = depth.data
        if hasattr(data, "detach"):
            data = data.detach().cpu().numpy()
        depth_map = np.asarray(data, dtype=np.float32)
        if depth_map.ndim != 2:
            raise RuntimeError("Depth map must be a two-dimensional array.")
        if not depth_map.size or not np.isfinite(depth_map).all():
            raise RuntimeError("Depth map must contain finite values.")
        return depth_map

    @staticmethod
    def _depth_estimation_from_result(result) -> DepthEstimation:
        depth_map = YoloDepthEstimationModelRepository._depth_array_from_result(result)
        height, width = depth_map.shape
        return DepthEstimation(
            width=int(width),
            height=int(height),
            depth_map=depth_map.tolist(),
        )

    @staticmethod
    def _probe_frame_count(source: str):
        capture = cv2.VideoCapture(source)
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            return count if count > 0 else None
        finally:
            capture.release()
