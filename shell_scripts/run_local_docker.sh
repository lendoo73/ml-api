#!/usr/bin/env bash
# Runs the working tree inside the published API image (no build or push).
# The local ./weights and ./build folders are used. Stop with Ctrl+C.
set -euo pipefail

cd "$(dirname "$0")/.."
IMAGE="${IMAGE:-lendoo73/ml-rest-api:1.0.0}"
PORT="${PORT:-8020}"
ROOT="$(pwd -W 2>/dev/null || pwd)"
ENV_FILE=()
[[ -f .env ]] && ENV_FILE=(--env-file .env)


# Reading large models through a Windows folder mount takes many minutes, so the
# Qwen edit weights are mirrored into a Docker volume (first copy: about 19 GB).
MODEL_DIR="face-swap/qwen-image-edit-2509-gguf-q4-k-m-local"
VOLUME="${QWEN_EDIT_VOLUME:-ml-api-local-qwen-edit}"
mkdir -p "weights/${MODEL_DIR}"
echo "Syncing Qwen edit weights into the Docker volume ${VOLUME}..."
MSYS_NO_PATHCONV=1 docker run --rm --user 0 --entrypoint sh \
  -v "${ROOT}/weights/${MODEL_DIR}:/src:ro" -v "${VOLUME}:/dst" "${IMAGE}" -c '
    for dir in diffusion_models loras text_encoders vae; do
      if [ -d "/src/$dir" ]; then cp -ru "/src/$dir" /dst/; fi
    done
    chown -R 1001:1001 /dst'

echo "Open http://localhost:${PORT}"
MSYS_NO_PATHCONV=1 docker run --rm --name ml-api-local --gpus all \
  -p "127.0.0.1:${PORT}:8000" \
  ${ENV_FILE[@]+"${ENV_FILE[@]}"} \
  -e MODEL_WEIGHTS_DIR=/app/weights \
  -v "${ROOT}:/app" \
  -v "${VOLUME}:/app/weights/${MODEL_DIR}" \
  "${IMAGE}"
