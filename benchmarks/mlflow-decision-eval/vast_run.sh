#!/usr/bin/env bash
set -euo pipefail
trap 'printf "BENCH_STATUS fatal bootstrap-or-script-line-%s\n" "$LINENO"' ERR
mkdir -p /workspace
cd /workspace
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 MLFLOW_DISABLE_AGENT_HINT=1
export MLFLOW_GENAI_EVAL_MAX_WORKERS=8 MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION=true
export MLFLOW_ENABLE_ASYNC_LOGGING=false PYTHONUNBUFFERED=1
image='vllm/vllm-openai@sha256:63551efc48aedc623bfc6e9fbb99a5d6a4db385aed8e50b10a5f425b5af51979'
branch_ref=$1
printf 'BENCH_STATUS bootstrap\n'
git clone --quiet --depth 1 --branch eval/mlflow-decision-benchmarks https://github.com/barakplasma/tev-d1-vllm-docs.git repo
cd repo
git checkout --quiet "$branch_ref"
python3 -m venv /workspace/mlflow-venv
/workspace/mlflow-venv/bin/python -m pip install --quiet --disable-pip-version-check -r benchmarks/mlflow-decision-eval/requirements.txt
eval_dir=/workspace/repo/benchmarks/mlflow-decision-eval
work=/workspace/mlflow-results
mkdir -p "$work"
nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version,memory.total --format=csv > "$work/hardware.txt"
python3 - <<'PY' > "$work/runtime.txt"
import importlib.metadata, sys
print('python',sys.version)
print('vllm',importlib.metadata.version('vllm'))
print('torch',importlib.metadata.version('torch'))
PY
for config in nemotron tev d1 mammoth; do
  printf 'BENCH_STATUS start %s\n' "$config"
  serve_options=()
  case "$config" in
   nemotron) model=nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16; revision=23d5cfcfa6df559b92b1d4be81c7d980055f829e; layout=state_sees_own_question;;
   tev) serve_options=(--logprobs-mode raw_logprobs); model=togethercomputer/Tev1-4B-experimental; revision=0b7becf017daa0e5eb222f8ce7483c8c8259c52f; layout=model-default;;
   d1) serve_options=(--logprobs-mode raw_logprobs); model=LiquidAI/d1-3B; revision=051bcc464b01b9f92942b364d9586b0ef5912432; layout=model-default;;
   mammoth) model=baselabs/mammoth-1; revision=858aab610d4d124315ebf72d2f36c5e7341f758f; layout=model-default;;
  esac
  out="$work/$config"
  mkdir -p "$out"
  cp "$eval_dir/evaluation.sqlite" "$out/evaluation.sqlite"
  started=$SECONDS
  setsid vllm serve "$model" --revision "$revision" --host 127.0.0.1 --port 8001 \
    --dtype bfloat16 --max-model-len 12288 --max-num-batched-tokens 12288 \
    --max-num-seqs 8 --max-logprobs 64 --enforce-eager --no-enable-prefix-caching "${serve_options[@]}" > "$out/server.log" 2>&1 &
  server_pid=$!
  server_ready=0
  while (( SECONDS - started < 850 )); do
    if curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:8001/health >/dev/null 2>&1; then server_ready=1; break; fi
    if ! kill -0 "$server_pid" 2>/dev/null; then break; fi
    sleep 3
  done
  status=0
  if (( server_ready )); then
    for dataset in when2call evalsafe; do
      printf 'BENCH_STATUS dataset %s %s\n' "$config" "$dataset"
      /workspace/mlflow-venv/bin/python "$eval_dir/evaluate.py" --database "$out/evaluation.sqlite" \
        --model "$model" --revision "$revision" --image-digest "$image" \
        --gpu 'NVIDIA A100 80GB' --layout "$layout" --run-label "$config-$dataset" \
        --dataset "$dataset" --export-jsonl "$out/requests.jsonl" > "$out/$dataset.log" 2>&1 || status=$?
      printf 'BENCH_STATUS dataset-end %s %s %s\n' "$config" "$dataset" "$status"
      if (( status )); then break; fi
    done
  else status=1; fi
  kill -TERM -- "-$server_pid" 2>/dev/null || true
  sleep 3
  kill -KILL -- "-$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  printf '%s\n' "$status" > "$out/status.txt"
  python3 - "$config" "$status" <<'PY'
import hashlib, io, pathlib, sys, tarfile
config,status=sys.argv[1:]
root=pathlib.Path('/workspace/mlflow-results')
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w:gz') as tar:
    for path in (root/'hardware.txt',root/'runtime.txt'):
        tar.add(path,arcname=path.name)
    for path in (root/config).rglob('*'):
        if path.is_file() and path.name != 'evaluation.sqlite' and not path.name.startswith('evaluation.sqlite-'):
            tar.add(path,arcname=path.relative_to(root))
blob=buffer.getvalue()
parts=[blob[i:i+170] for i in range(0,len(blob),170)]
for index,part in enumerate(parts):
    print(f'BENCH_DATA {config} {index:06d} {hashlib.sha256(part).hexdigest()} {part.hex()}',flush=True)
print(f'BENCH_MANIFEST {config} {status} {len(parts)} {hashlib.sha256(blob).hexdigest()}',flush=True)
PY
done
printf 'BENCH_STATUS done\n'
