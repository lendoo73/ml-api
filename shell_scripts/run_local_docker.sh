#!/usr/bin/env bash
# Runs the working tree inside the published API image (no build or push).
# The local ./weights and ./build folders are used. Stop with Ctrl+C.
set -euo pipefail

cd "$(dirname "$0")/.."
IMAGE="${IMAGE:-lendoo73/ml-rest-api:1.0.1}"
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

MODEL_MOUNTS=(-v "${VOLUME}:/app/weights/${MODEL_DIR}")
H3_DIR="face-swap/minimax-h3-gguf-q4-k-m-local"
if [[ -d "weights/${H3_DIR}" ]]; then
  H3_VOLUME="${H3_VOLUME:-ml-api-local-h3}"
  echo "Syncing H3 weights into the Docker volume ${H3_VOLUME}..."
  MSYS_NO_PATHCONV=1 docker run --rm --user 0 --entrypoint sh \
    -v "${ROOT}/weights/${H3_DIR}:/src:ro" -v "${H3_VOLUME}:/dst" "${IMAGE}" -c '
      set -eu
      for dir in diffusion_models loras text_encoders clip_projections vae latent_upscale_models; do
        if [ -d "/src/$dir" ]; then cp -ru "/src/$dir" /dst/; fi
      done
      chown -R 1001:1001 /dst'
  MODEL_MOUNTS+=(-v "${H3_VOLUME}:/app/weights/${H3_DIR}")
fi

echo "Open http://localhost:${PORT}"
MSYS_NO_PATHCONV=1 docker run --rm --name ml-api-local --gpus all \
  -p "127.0.0.1:${PORT}:8000" \
  ${ENV_FILE[@]+"${ENV_FILE[@]}"} \
  -e MODEL_WEIGHTS_DIR=/app/weights \
  -e "FACE_SWAP_H3_LOW_MEMORY=${FACE_SWAP_H3_LOW_MEMORY:-1}" \
  -v "${ROOT}:/app" \
  "${MODEL_MOUNTS[@]}" \
  "${IMAGE}"
