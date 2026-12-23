# ML REST API

GPU-enabled FastAPI service for machine-learning inference, including object detection, classification, segmentation, pose estimation, and face-swap workflows. The API serves its web UI and interactive API documentation.

## Images

- API: [`lendoo73/ml-rest-api:1.0.0`](https://hub.docker.com/r/lendoo73/ml-rest-api)
- Face-swap video worker: [`lendoo73/ml-rest-api-video-worker:1.0.0`](https://hub.docker.com/r/lendoo73/ml-rest-api-video-worker)

The API and video worker are separate containers. Use the project's Compose deployment so the API can reach the worker over the private Compose network.

## Requirements

- NVIDIA GPU with a compatible NVIDIA driver
- Docker Engine/Desktop with NVIDIA GPU support and Docker Compose v2
- Local model weights mounted at `/app/weights`

The images include CUDA-enabled runtime components, but do not include the host GPU or driver. This deployment is not guaranteed to run on CPU-only hosts.

## Deploy

Clone the source repository, prepare the deployment files and model weights in [`deploy/cloudflare/`](https://github.com/lendoo73/ml-api/tree/main/deploy/cloudflare), then run from that folder. Keep the deployment's `.env`, `config.json`, `.cloudflared/`, `model_weights/`, and FaceFusion workflow file alongside the Compose file; these are host-specific inputs and are not baked into the image.

```shell
docker compose pull
docker compose up -d
```

The API is available at `http://localhost:8010`; interactive API documentation is at `http://localhost:8010/api/docs`.

The Compose configuration keeps downloaded/runtime model files in the local `model_weights` directory. Back up that directory before moving the deployment to another computer; Docker volumes and bind-mounted files are local to each host.
The depth-estimation checkpoint is stored at
`model_weights/depth-estimation/yolo26x-depth.pt` on each host.

## Frontend runtime configuration

The frontend fetches `/config.json` at runtime to get its API URL. Keep a deployment-specific `config.json` beside the Compose file and bind-mount it into the API container:

```yaml
volumes:
  - ./config.json:/app/build/config.json
```

For the desktop deployment using the existing Cloudflare hostname, the file should contain:

```json
{
  "API_URL": "https://braintumor.ml-api.uk"
}
```

Use the public URL for a Cloudflare deployment. A `localhost` API URL in this file would refer to each visitor's own computer, not the deployed container.

## Security and model licenses

Do not publish `.env` files, API keys, tunnel credentials, or other secrets in this image or its documentation. Some model assets have separate license terms; review the relevant model cards and licenses before use or redistribution.
