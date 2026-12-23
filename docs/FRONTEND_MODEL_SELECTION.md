# Frontend model selection

The consolidated prediction endpoints select a model with the `model` query
parameter instead of using a model-specific URL. Model names are fixed
server-side selectors; do not send weight filenames or filesystem paths.

## Selectable models

| Domain | `model` values | Supported sources |
| --- | --- | --- |
| Object detection | `yolo26x`, `face-mask-detect`, `road-sign-detect`, `knife` | Image, video, webcam, image search |
| Classification | `yolo26x-cls`, `chest-xray`, `weather` | `chest-xray`: image upload, image URL, image search. `yolo26x-cls` and `weather`: image upload, image URL, image search, video, webcam |
| Oriented bounding box | `yolo26x-obb`, `car-parking-lot` | Image, video, webcam |
| Instance segmentation | `yolo26x-seg`, `brain-tumor`, `pothole` | `brain-tumor`: image and ZIP batch only. `yolo26x-seg` and `pothole`: image, video, webcam |
| Semantic segmentation | `yolo26{n,s,m,l,x}-sem`, `yolo26{n,s,m,l,x}-sem-ade20k` | Image, video, webcam |

Semantic segmentation models use the YOLO26 `n`, `s`, `m`, `l`, and `x` sizes
trained on Cityscapes or ADE20K. Selectors map to the corresponding official
Ultralytics weight files and are downloaded automatically when missing. JSON
responses contain a dense `class_map` (one class ID per pixel), its `width` and
`height`, and a `class_names` mapping; they are not instance masks or boxes.

Use the model list for the specific source endpoint. For example, do not offer
`chest-xray` as a video or webcam choice, or `brain-tumor` for video or webcam.
The instance-segmentation batch endpoint is available only for `brain-tumor`.

## Endpoint pattern

Image upload requests use `POST` with a multipart `source` file. Image URLs and
image-search requests use `GET`. Video uploads use `POST`; video URLs use `GET`.
The selected model is a query parameter for all these requests:

```text
/api/{domain}/predict?model={model-name}
/api/{domain}/predict/video?model={model-name}
/api/{domain}/predict/webcam?model={model-name}
```

Semantic segmentation is available at `/api/semantic_segmentation/predict` for
image upload (`POST`) and URL (`GET`), `/api/semantic_segmentation/predict/video`
for video upload (`POST`) and URL (`GET`), and
`/api/semantic_segmentation/predict/webcam` for WebSocket webcam frames. Video
JSON requests return a `job_id`, polled at
`/api/semantic_segmentation/predict/video/progress/{job_id}`.

Depth estimation uses the fixed `yolo26x-depth` model and does not accept a
`model` selector. For video URLs (`GET`) and uploads (`POST`) at
`/api/depth_estimation/predict/video`, request `output=depth_map` to receive
`text/event-stream` events incrementally. Each `frame` event provides
`frame_index`, `width`, `height`, `progress`, and `depth_deflate`: base64
containing zlib-compressed, row-major little-endian float32 depths in meters.
A `completed` event provides `frame_count`; a `failed` event provides `error`.
The existing `output=json` job and `output=video` MP4 remain available.

Omitting `model` selects the domain's default model. Prefer sending it
explicitly so the selected model is clear in the request and frontend state.

## Examples

Upload an image to the knife detector:

```bash
curl -X POST "https://<api-host>/api/object_detection/predict?model=knife" \
  -F "source=@image.jpg"
```

Classify an image with the chest-X-ray model:

```bash
curl -X POST "https://<api-host>/api/classification/predict?model=chest-xray" \
  -F "source=@scan.png"
```

Classify an image URL with the weather model:

```text
GET https://<api-host>/api/classification/predict?model=weather&source=https%3A%2F%2Fexample.com%2Fimage.jpg
```

Run the car-parking OBB model instead of using a separate car-parking endpoint:

```bash
curl -X POST "https://<api-host>/api/oriented_bounding_box/predict?model=car-parking-lot" \
  -F "source=@parking.jpg"
```

Run pothole instance segmentation with its model-specific options. Pothole `classes`
must be zero-based numeric IDs:

```bash
curl -X POST "https://<api-host>/api/instance_segmentation/predict?model=pothole&imgsz=640&max_det=300&retina_masks=true&classes=0" \
  -F "source=@road.jpg"
```

The brain-tumor model supports ZIP batch prediction:

```bash
curl -X POST "https://<api-host>/api/instance_segmentation/predict/batch?model=brain-tumor" \
  -F "source=@scans.zip"
```

WebSocket examples use the same selector in the connection URL:

```text
/api/object_detection/predict/webcam?model=road-sign-detect
/api/classification/predict/webcam?model=weather
/api/oriented_bounding_box/predict/webcam?model=car-parking-lot
/api/instance_segmentation/predict/webcam?model=pothole
/api/semantic_segmentation/predict/webcam?model=yolo26x-sem-ade20k
```

Send each webcam frame as binary image bytes; each frame receives a JSON
prediction response. Semantic webcam responses wrap the frame's dense `class_map`
result in a one-element array. JSON video prediction requests return a `job_id`;
poll the domain's `/predict/video/progress/{job_id}` endpoint for progress and
results.

## Legacy model-specific URLs (removed)

These `/api/segmentation` URLs are historical and are no longer supported. Use
the replacement instance-segmentation endpoints when migrating callers:

| Legacy URL (removed) | Replacement |
| --- | --- |
| `/api/object_detection/face_mask/predict` | `/api/object_detection/predict?model=face-mask-detect` |
| `/api/object_detection/road_signs/predict` | `/api/object_detection/predict?model=road-sign-detect` |
| `/api/classification/chest_xray/predict` | `/api/classification/predict?model=chest-xray` |
| `/api/classification/weather/predict` | `/api/classification/predict?model=weather` |
| `/api/car_parking_lot/predict` | `/api/oriented_bounding_box/predict?model=car-parking-lot` |
| `/api/segmentation/pothole/predict` | `/api/instance_segmentation/predict?model=pothole` |
| `/api/segmentation/brain_tumor/predict` | `/api/instance_segmentation/predict?model=brain-tumor` |

## Multi-model prediction

Use `/api/multi_model/predict` to run multiple allowlisted model identifiers on
the same image or video. The `models` list selects model implementations;
`model_options` is an optional object keyed by those selected identifiers.
Do not pass detector weight names as top-level model identifiers.

```text
POST /api/multi_model/predict
GET  /api/multi_model/predict?source={image-url}
POST /api/multi_model/predict/video
GET  /api/multi_model/predict/video?source={video-url}
GET  /api/multi_model/predict/video/progress/{job_id}
WS   /api/multi_model/predict/webcam
```

For upload routes, send `source` as a multipart file, repeat the `models` form
field for each selection, and provide `model_options` as a JSON string form
field. URL routes use `source` and repeated `models` query parameters; encode
`model_options` as a JSON string query parameter. For example, select the knife
detector and pose estimator:

```json
{
  "models": ["object-detection", "pose-estimation"],
  "model_options": {
    "object-detection": {
      "model": "knife"
    },
    "pose-estimation": {
      "tracking": true
    }
  }
}
```

For an upload request, send the `models` field twice with values
`object-detection` and `pose-estimation`. Image responses contain a `predictions`
object keyed by model identifier. Video requests return a `job_id`; poll the
progress endpoint for aggregate progress and frame results, which are also
keyed by model identifier.

The `object-detection` option accepts `yolo26x`, `face-mask-detect`,
`road-sign-detect`, or `knife`; when omitted it defaults to `yolo26x`. For
example, select only that existing model identifier when using knife weights:

```json
{
  "models": ["object-detection"],
  "model_options": {
    "object-detection": {
      "model": "knife"
    }
  }
}
```

For webcam prediction, send an initial WebSocket JSON message with `models` as
a list and `model_options` as an object, then send each frame as binary image
bytes. Each frame receives one combined JSON response. Supported top-level
model identifiers are `object-detection`, `road-sign-detection`,
`face-mask-detection`, `pose-estimation`, `instance-segmentation`,
`pothole-instance-segmentation`, `brain-tumor-instance-segmentation`, `classification`,
`chest-xray-classification`, `weather-classification`,
`oriented-bounding-box`, and `car-parking-lot`.
