#!/usr/bin/env bash
set -euo pipefail

# ── Configuration ─────────────────────────────────────────────────────────────
IMAGE_NAME="fdl2026"
CONTAINER_NAME="fdl2026_dev"
WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Helper ────────────────────────────────────────────────────────────────────
log() { echo -e "\e[1;34m[docker_run]\e[0m $*"; }
err() { echo -e "\e[1;31m[docker_run] ERROR:\e[0m $*" >&2; exit 1; }

# ── Checks ────────────────────────────────────────────────────────────────────
command -v docker &>/dev/null || err "Docker is not installed or not in PATH."

[[ -f "${WORKSPACE_DIR}/Dockerfile" ]] \
    || err "Dockerfile not found in ${WORKSPACE_DIR}"

[[ -f "${WORKSPACE_DIR}/deps/2.3.4.tar.gz" ]] \
    || err "deps/2.3.4.tar.gz not found — place the SystemC 2.3.4 tarball there first."

[[ -f "${WORKSPACE_DIR}/deps/systemc-ams-2.3.4.tar" ]] \
    || err "deps/systemc-ams-2.3.4.tar not found — place the SystemC-AMS tarball there first."

# ── Build ─────────────────────────────────────────────────────────────────────
log "Building image '${IMAGE_NAME}' from ${WORKSPACE_DIR} ..."
docker build \
    --progress=plain \
    -t "${IMAGE_NAME}" \
    "${WORKSPACE_DIR}"

log "Image '${IMAGE_NAME}' built successfully."

# ── Remove stale container if it exists ──────────────────────────────────────
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    log "Removing existing container '${CONTAINER_NAME}' ..."
    docker rm -f "${CONTAINER_NAME}"
fi

# ── Run ───────────────────────────────────────────────────────────────────────
log "Starting container '${CONTAINER_NAME}' ..."
log "Workspace mounted at /workspace inside the container."

docker run -it \
    --name "${CONTAINER_NAME}" \
    --hostname "${CONTAINER_NAME}" \
    -v "${WORKSPACE_DIR}:/workspace" \
    -w /workspace \
    "${IMAGE_NAME}" \
    bash