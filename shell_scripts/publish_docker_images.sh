#!/usr/bin/env bash
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"

set -euo pipefail

usage() {
  cat <<'HELP'
Build and push the ML API and Face-Swap video-worker images to Docker Hub.

Usage:
  bash shell_scripts/publish_docker_images.sh [--help]

The script reads major/minor/patch from version.json, builds both images for
linux/amd64 using Docker Buildx, and pushes them directly to:
  lendoo73/ml-rest-api:<version>
  lendoo73/ml-rest-api-video-worker:<version>

Requirements:
  - Docker Desktop with Buildx available and a working BuildKit builder
  - Python 3 available as `python` to read version.json
  - Authenticated Docker Hub session (`docker login`)
  - Network access to Docker Hub

The script does not create or move `latest`. It checks each remote release tag
before building. If a tag already exists, it asks `Overwrite this tag? [y/N]`.
Type `y` to replace it; type `n` or press Enter to stop. Any other input aborts.
A failure during the second image build/push can leave the first image published.
Examples:
  bash /c/Codes/Full_stack_projects/ML-Models/ML-Api/shell_scripts/publish_docker_images.sh --help
  bash /c/Codes/Full_stack_projects/ML-Models/ML-Api/shell_scripts/publish_docker_images.sh

Exit status:
  0  Help shown or both image pushes succeeded
  1  Prerequisite, registry lookup, overwrite confirmation, build, or push failed
HELP
}

if [[ $# -gt 0 ]]; then
  if [[ $# -eq 1 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
    usage
    exit 0
  fi
  printf 'Error: unsupported argument. Use --help for usage.\n' >&2
  exit 1
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

if ! command -v docker >/dev/null 2>&1; then
  printf 'Error: Docker CLI was not found on PATH.\n' >&2
  exit 1
fi
if ! docker buildx version >/dev/null 2>&1; then
  printf 'Error: Docker Buildx is unavailable. Enable/install Buildx in Docker Desktop.\n' >&2
  exit 1
fi
if ! command -v python >/dev/null 2>&1; then
  printf 'Error: Python 3 was not found on PATH; it is required to read version.json.\n' >&2
  exit 1
fi

VERSION="$(python - "$PROJECT_ROOT/version.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as version_file:
    version = json.load(version_file)
parts = [version.get(part) for part in ("major", "minor", "patch")]
if any(type(part) is not int or part < 0 for part in parts):
    raise SystemExit("version.json must contain non-negative integer major, minor, and patch fields")
print(".".join(str(part) for part in parts))
PY
)" || {
  printf 'Error: could not read a valid major/minor/patch version from version.json.\n' >&2
  exit 1
}

API_IMAGE="lendoo73/ml-rest-api:$VERSION"
WORKER_IMAGE="lendoo73/ml-rest-api-video-worker:$VERSION"

check_remote_tag() {
  local image="$1"
  local inspect_output
  local inspect_status

  if inspect_output="$(docker buildx imagetools inspect "$image" 2>&1)"; then
    printf 'Remote tag already exists: %s\n' "$image" >&2
    local confirmation
    read -r -p "Overwrite this tag? [y/N] " confirmation || confirmation="n"
    case "$confirmation" in
      y|Y)
        ;;
      n|N|"")
        printf 'Aborted without publishing.\n' >&2
        return 1
        ;;
      *)
        printf 'Enter y to overwrite or n to stop; aborting without publishing.\n' >&2
        return 1
        ;;
    esac
    return 0
  else
    inspect_status=$?
  fi

  if printf '%s' "$inspect_output" | grep -Eiq 'not found|manifest unknown|no such manifest|404'; then
    return 0
  fi

  printf 'Error: registry lookup failed for %s (exit %s). Check Docker Hub login and network, then retry.\n' "$image" "$inspect_status" >&2
  return 1
}

printf 'Release tag: %s\n' "$VERSION"
printf 'Checking registry tags before building...\n'
check_remote_tag "$API_IMAGE"
check_remote_tag "$WORKER_IMAGE"

printf 'Building and pushing %s...\n' "$API_IMAGE"
docker buildx build \
  --platform linux/amd64 \
  --file "$PROJECT_ROOT/Dockerfile" \
  --tag "$API_IMAGE" \
  --push \
  "$PROJECT_ROOT"

printf 'Building and pushing %s...\n' "$WORKER_IMAGE"
docker buildx build \
  --platform linux/amd64 \
  --file "$PROJECT_ROOT/face_swap_video_worker/Dockerfile" \
  --tag "$WORKER_IMAGE" \
  --push \
  "$PROJECT_ROOT"

printf 'Published both images successfully with tag %s.\n' "$VERSION"