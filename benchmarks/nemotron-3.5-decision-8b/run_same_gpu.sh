#!/usr/bin/env bash
set -euo pipefail

archive=$(realpath "$1")
output=$(realpath -m "$2")
image_digest=$3
shift 3
if (( $# == 0 )); then
  set -- nemotron-accuracy nemotron-throughput
fi

mkdir -p "$output"
script_dir=$(cd "$(dirname "$0")" && pwd)
server_pid=
gpu_sampler_pid=
cleanup() {
  if [[ -n "$gpu_sampler_pid" ]]; then kill "$gpu_sampler_pid" 2>/dev/null || true; fi
  if [[ -n "$server_pid" ]]; then
    kill -TERM -- "-$server_pid" 2>/dev/null || true
    for ((seconds=0; seconds<15; seconds++)); do
      if ! kill -0 -- "-$server_pid" 2>/dev/null; then break; fi
      sleep 1
    done
    kill -KILL -- "-$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  gpu_sampler_pid=
  server_pid=
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1
export VLLM_NO_USAGE_STATS=1
port=8001
python_bin=$(command -v python3)
vllm_bin=$(command -v vllm)
timestamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

{
  printf 'image_digest=%s\npython_bin=%s\nvllm_bin=%s\n' "$image_digest" "$python_bin" "$vllm_bin"
  "$python_bin" -c 'import importlib.metadata, sys; print(sys.version); print("vllm", importlib.metadata.version("vllm")); print("torch", importlib.metadata.version("torch"))'
  nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version,memory.total --format=csv
  uname -sm
} > "$output/runtime.txt"

for config in "$@"; do
  model=nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16
  revision=23d5cfcfa6df559b92b1d4be81c7d980055f829e
  serve_options=()
  replay_options=()
  case "$config" in
    nemotron-accuracy) layout=state_sees_own_question ;;
    nemotron-throughput) layout=state_sees_no_questions ;;
    mammoth)
      model=baselabs/mammoth-1
      revision=858aab610d4d124315ebf72d2f36c5e7341f758f
      layout=model-default
      ;;
    tev|d1)
      layout=model-default
      serve_options=(--logprobs-mode raw_logprobs)
      replay_options=(--retain-chat-options)
      if [[ "$config" == tev ]]; then
        model=togethercomputer/Tev1-4B-experimental
        revision=0b7becf017daa0e5eb222f8ce7483c8c8259c52f
      else
        model=LiquidAI/d1-3B
        revision=051bcc464b01b9f92942b364d9586b0ef5912432
      fi
      ;;
    *) printf 'Unknown configuration %s\n' "$config" >&2; exit 2 ;;
  esac

  run="$output/$config"
  mkdir "$run"
  printf '%s starting %s\n' "$(timestamp)" "$config"
  nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 2 > "$run/gpu.csv" &
  gpu_sampler_pid=$!
  command=("$vllm_bin" serve "$model" --revision "$revision" --host 127.0.0.1 --port "$port"
    --dtype bfloat16 --max-model-len 12288 --max-num-batched-tokens 12288
    --max-num-seqs 8 --enforce-eager --no-enable-prefix-caching "${serve_options[@]}")
  printf '%q' "${command[0]}" > "$run/command.txt"
  printf ' %q' "${command[@]:1}" >> "$run/command.txt"
  printf '\n' >> "$run/command.txt"
  started=$SECONDS
  setsid "${command[@]}" > "$run/server.log" 2>&1 &
  server_pid=$!
  while ! curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    if ! kill -0 "$server_pid" 2>/dev/null || (( SECONDS - started >= 780 )); then
      printf 'Startup failed after %s seconds\n' "$((SECONDS - started))" > "$run/status.txt"
      tail -30 "$run/server.log" >&2
      exit 1
    fi
    sleep 2
  done
  printf '%s\n' "$((SECONDS - started))" > "$run/startup_seconds.txt"
  printf '%s running %s\n' "$(timestamp)" "$config"
  if timeout --kill-after=10s 1200s "$python_bin" "$script_dir/replay_vllm.py" "$archive" "$run/replay" \
      --model "$model" --revision "$revision" --image-digest "$image_digest" \
      --layout "$layout" --port "$port" "${replay_options[@]}" > "$run/client.log" 2>&1; then
    printf 'Complete\n' > "$run/status.txt"
    printf '%s completed %s\n' "$(timestamp)" "$config"
  else
    printf 'Replay failed\n' > "$run/status.txt"
    tail -30 "$run/client.log" >&2
    exit 1
  fi
  cleanup
done
