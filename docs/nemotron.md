# NVIDIA Nemotron 3.5 Decision 8B on vLLM

[Overview](index.md) · [Benchmark comparison](comparison.md)

The text/JSON checkpoint has 8.49B parameters, a dedicated decision head, and an OpenMDW 1.1 license. The [December local evaluation](comparison.md#december-17-local-nemotron-results) verified native vLLM serving in BF16 on an L40S. The weights require about 17 GB before runtime overhead.

## Run on an existing GPU host

```sh
docker run --rm --gpus all --shm-size=1g \
  -p 127.0.0.1:8001:8000 \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  vllm/vllm-openai@sha256:63551efc48aedc623bfc6e9fbb99a5d6a4db385aed8e50b10a5f425b5af51979 \
  nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
  --revision 23d5cfcfa6df559b92b1d4be81c7d980055f829e \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 \
  --max-model-len 12288 --max-num-batched-tokens 12288 \
  --max-num-seqs 8 --enforce-eager --no-enable-prefix-caching
```

NVIDIA's example uses a 32,768-token limit. The flags above match the 12,288-token local benchmark. Mirror the pinned image and full model snapshot into approved internal storage for air-gapped deployment.

## Replay the original suite

From the repository root, use the included `four-model-data-20261026.zip`. Python 3.11+ is sufficient for the client.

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

The [benchmark reproducibility instructions](https://github.com/barakplasma/tev-d1-vllm-docs/tree/main/benchmarks/nemotron-3.5-decision-8b) include an external Vast.ai cleanup watchdog. The recorded local inference and the December hosted quality measurements are available as separate data.

References: [BF16 model card and serving examples](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16), [NVIDIA release article](https://developer.nvidia.com/blog/nvidia-nemotron-3-5-decision-brings-fast-accurate-decisions-to-ai-agents/).
