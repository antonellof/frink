#!/usr/bin/env bash
# Run a real GGUF through a built server image. Pass --gpus all after
# the backend on a host with the NVIDIA Container Toolkit.
set -euo pipefail

image=${1:?usage: smoke-container.sh IMAGE cpu|cuda [DOCKER_RUN_OPTIONS...]}
backend=${2:?expected backend: cpu or cuda}
shift 2
case "$backend" in
    cpu) cuda=0; fixture=llama_biases_tiny.gguf ;;
    cuda) cuda=1; fixture=qwen35_q8_tiny.gguf ;;
    *) echo "expected backend: cpu or cuda" >&2; exit 2 ;;
esac

root=$(cd "$(dirname "$0")/.." && pwd)
fixture="$root/crates/frink-models/tests/fixtures/$fixture"
key=frink-container-smoke
container=$(docker run -d "$@" -p 127.0.0.1::8383 \
    --mount "type=bind,src=$fixture,dst=/models/smoke.gguf,readonly" \
    -e FRINK_MODEL_PATH=/models/smoke.gguf -e FRINK_API_KEY="$key" \
    -e FRINK_CUDA="$cuda" -e FRINK_CUDA_COUNT="$cuda" "$image")
cleanup() {
    status=$?
    if (( status != 0 )); then
        docker logs "$container" >&2 || true
    fi
    docker rm -f "$container" >/dev/null
    exit "$status"
}
trap cleanup EXIT

url="http://$(docker port "$container" 8383/tcp)"
ready=false
for _ in {1..60}; do
    if curl --fail --silent --max-time 2 "$url/health" |
        jq -e --arg backend "$backend" '
            .state == "ready" and
            any(.capabilities[]; .id == "real_weights" and .available) and
            ($backend == "cpu" or any(.capabilities[]; .id == "cuda" and .available))
        ' >/dev/null; then
        ready=true
        break
    fi
    if [[ $(docker inspect --format '{{.State.Running}}' "$container") != true ]]; then
        exit 1
    fi
    sleep 1
done
[[ "$ready" == true ]]

curl --fail-with-body --silent --show-error --max-time 60 "$url/v1/completions" \
    -H "Authorization: Bearer $key" -H 'Content-Type: application/json' \
    -d '{"prompt":"Hi","max_tokens":2,"temperature":0}' |
    jq -e '.usage.completion_tokens > 0'

if [[ "$backend" == cuda ]]; then
    # Device discovery alone can report a GPU even if inference fell
    # back to the CPU. Require transfers from an actual CUDA step.
    docker logs "$container" 2>&1 |
        grep -E 'frink: cuda (prefill step|decode token) .* (h2d|d2h)=[1-9]'
fi
