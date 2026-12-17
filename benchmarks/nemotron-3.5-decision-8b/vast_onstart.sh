#!/usr/bin/env bash
set -euo pipefail

image=$1
shift
if (( $# == 0 )); then
  set -- nemotron-accuracy nemotron-throughput
fi
cd /workspace/decision-benchmark
mkdir -p results
printf 'BENCH_STATUS bootstrap\n'
curl -fL --silent --show-error --retry 2 --max-time 60 \
  https://raw.githubusercontent.com/barakplasma/tev-d1-vllm-docs/04dc985f6ba50d936a7fbb44d2a6685996c8300e/four-model-data-20261026.zip \
  -o four-model-data-20261026.zip
printf '%s  %s\n' 771dac3410a25b6e612c5bb910114ef4d2d079cbf9de91d2acda79fc39046276 four-model-data-20261026.zip | sha256sum --check

for config in "$@"; do
  printf 'BENCH_STATUS start %s\n' "$config"
  bash run_same_gpu.sh four-model-data-20261026.zip results "$image" "$config" &
  benchmark_pid=$!
  (
    while kill -0 "$benchmark_pid" 2>/dev/null; do
      sleep 30
      for logfile in "results/$config/server.log" "results/$config/client.log"; do
        if [[ -r "$logfile" ]]; then
          tail -3 "$logfile" | sed -E "s/^/BENCH_DIAGNOSTIC $config /"
        fi
      done
    done
  ) &
  progress_pid=$!
  result=0
  wait "$benchmark_pid" || result=$?
  kill "$progress_pid" 2>/dev/null || true
  if (( result != 0 )); then
    for logfile in "results/$config/server.log" "results/$config/client.log"; do
      if [[ -r "$logfile" ]]; then
        tail -40 "$logfile" | sed -E "s/^/BENCH_DIAGNOSTIC $config /"
      fi
    done
  fi
  python3 - "$config" "$result" <<'PY'
import hashlib
import io
from pathlib import Path
import sys
import tarfile

config, exit_code = sys.argv[1:]
folder = Path("results") / config
allowed = {"runtime.txt", "requests.jsonl", "summary.json", "search_tasks.json", "pipeline_search.json",
           "provenance.json", "gpu.csv", "command.txt", "startup_seconds.txt", "status.txt",
           "server.log", "client.log"}
buffer = io.BytesIO()
with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
    runtime = Path("results/runtime.txt")
    if runtime.is_file():
        archive.add(runtime, arcname="runtime.txt")
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name in allowed:
            archive.add(path, arcname=path.relative_to("results"))
archive = buffer.getvalue()
parts = [archive[index:index + 170] for index in range(0, len(archive), 170)]
for number, part in enumerate(parts):
    checksum = hashlib.sha256(part).hexdigest()
    print(f"BENCH_DATA {config} {number:06d} {checksum} {part.hex()}", flush=True)
print(f"BENCH_MANIFEST {config} {exit_code} {len(parts)} {hashlib.sha256(archive).hexdigest()}", flush=True)
PY
done
printf 'BENCH_STATUS done\n'
