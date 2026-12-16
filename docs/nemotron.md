# NVIDIA Nemotron 3.5 Decision 8B on vLLM

[Overview](index.md) · [Benchmark comparison](comparison.md)

The BF16 checkpoint is text/JSON only and uses a dedicated decision head. NVIDIA documents native vLLM serving using the model-specific image; stock October v0.32.0 is not confirmed compatible. The checkpoint is 8.49B parameters, under OpenMDW 1.1. Use BF16 on L40S (about 17 GB weights plus overhead), not the Blackwell NVFP4 export.

## Run on an existing GPU host

```sh
docker run --rm --gpus all --shm-size=1g \
  -p 127.0.0.1:8001:8000 \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  vllm/vllm-openai:nemotron-3.5-decision-8b \
  nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 \
  --max-model-len 12288 --max-num-batched-tokens 12288 \
  --max-num-seqs 8 --enforce-eager --no-enable-prefix-caching
```

NVIDIA's example uses a 32,768-token limit; the smaller configuration above targets the original benchmark. Verify the flags against the selected image before provisioning. Record the image digest, model revision, actual hardware and settings; mirror these artifacts for air-gapped deployment. This launch command is documentation-derived, not newly GPU-tested.

## Replay the original suite

From the repository root, obtain the original [October archive](https://chatgpt.com/library?file_id=libfile_4449787fce7081919e38587d5a80c480&account_id=personal). Python 3.11+ is sufficient for the client.

```sh
python3 benchmarks/nemotron-3.5-decision-8b/replay_vllm.py \
  four-model-data-20261026.zip prepared --prepare-only

python3 benchmarks/nemotron-3.5-decision-8b/replay_vllm.py \
  four-model-data-20261026.zip run-accuracy \
  --layout state_sees_own_question

python3 benchmarks/nemotron-3.5-decision-8b/replay_vllm.py \
  four-model-data-20261026.zip run-throughput \
  --layout state_sees_no_questions
```

Each run validates the archive, filters eight unsupported image requests and omits chat-generation probes. It preserves the original scoring inputs, checks decision response shapes, and uses loopback HTTP only. The default layout reads each state with its own question; the throughput layout shares the state across questions. Record them separately. Use `--quality-only` to omit load probes and compound-search reruns if the GPU time budget is tight; the prefilter workflow still runs.

The scripts do not allocate GPU instances or enforce external billing caps; set a provider timeout before using a rented GPU. The remaining local benchmark requires a funded, compatible GPU. The December hosted results are not proof of local performance.

References: [BF16 model card and serving examples](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16), [NVIDIA release article](https://developer.nvidia.com/blog/nvidia-nemotron-3-5-decision-brings-fast-accurate-decisions-to-ai-agents/).
