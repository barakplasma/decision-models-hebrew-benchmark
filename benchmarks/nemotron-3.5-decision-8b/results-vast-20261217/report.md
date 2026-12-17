# Nemotron 3.5 Decision 8B on a single Vast.ai L40S

Measured December 17, 2026 on instance **66407227**, Vast machine **53018**. Both layouts used the same physical NVIDIA L40S with 46,068 MiB visible VRAM. The BF16 checkpoint was `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16@23d5cfcfa6df559b92b1d4be81c7d980055f829e`. The `linux/amd64` serving image was `vllm/vllm-openai@sha256:63551efc48aedc623bfc6e9fbb99a5d6a4db385aed8e50b10a5f425b5af51979`. The container reported vLLM `0.35.0rc1.dev724+g910d7541d`, Torch `2.14.0+cu132`, and driver `595.91.07`. [Runtime manifest](runtime.txt)

Both layouts completed all 752 original text quality requests, with zero errors in the recorded quality, load, warmup, or search requests. The eight image requests are unsupported on this text-only checkpoint. The accuracy layout was `state_sees_own_question` and the packed layout was `state_sees_no_questions`. Each used native `POST /v1/systemone`, an HTTP client in the same container, eager execution, disabled prefix caching, a 12,288-token context and batch limit, and eight maximum concurrent sequences. Each load cell used one warmup and the archived two-second submission window, then drained in-flight requests. Four-question cells use the archived question repeated under four IDs. Input-token throughput, successful request rates, and p95 and p99 latency for all 24 cells are in [serving.csv](serving.csv).

The pinned vLLM image rejects a top-level `instructions` field for Nemotron. The replay carries the verbatim global instruction and the original evidence as separate fields in the state for requests that originally supplied a global instruction. Baseline state is unchanged and original question text, option labels, expected answers, ranking groups, and scoring are preserved. Prompt placement differs from the historical and hosted replays. [Pinned vLLM documentation](https://github.com/vllm-project/vllm/blob/910d7541d864bc0c637d19e4561fb54c2a25393b/docs/models/structured_decisions_models.md#attention-layout)

## Live quality on the improved prompts

| Configuration | NOUL EN / HE | Mail eligibility EN / HE | Houses EN / HE | nDCG@5 EN / HE |
|---|---:|---:|---:|---:|
| Nemotron accuracy | 100.0% / 100.0% | 100.0% / 95.8% | 88.9% / 86.1% | 0.9477 / 0.9393 |
| Nemotron throughput | 100.0% / 100.0% | 100.0% / 95.8% | 80.6% / 80.6% | 0.9815 / 0.9871 |

## Live short-state HTTP performance

| Configuration | q1 c1 median / p95 / p99 ms | q1 c8 decisions/s | q1 c8 USD/M | q4 c8 median / p95 / p99 ms | q4 c8 decisions/s | q4 c8 USD/M |
|---|---:|---:|---:|---:|---:|---:|
| Nemotron accuracy | 42.0 / 42.5 / 43.8 | 38.8 | 5.45 | 816.5 / 820.9 / 821.8 | 39.0 | 5.42 |
| Nemotron throughput | 42.2 / 42.6 / 43.5 | 38.7 | 5.46 | 470.2 / 477.6 / 480.3 | 67.4 | 3.14 |

## Four-question Nemotron throughput at concurrency 8

| Input state | Accuracy decisions/s | Packed decisions/s | Speedup | Accuracy median ms | Packed median ms |
|---|---:|---:|---:|---:|---:|
| Short | 39.01 | 67.35 | 1.73× | 816.5 | 470.2 |
| Medium | 18.71 | 44.27 | 2.37× | 1706.2 | 722.7 |
| Long | 4.45 | 15.32 | 3.45× | 5182.4 | 2084.2 |

## Live English and Hebrew email search

| Configuration | Full baseline | Full improved | Metadata prefilter |
|---|---:|---:|---:|
| Nemotron accuracy | 2/4 | 2/4 | 4/4 |
| Nemotron throughput | 3/4 | 3/4 | 4/4 |

## Model launch and GPU measurements

| Configuration | Startup seconds | Peak GPU MiB | Mean GPU utilization after startup |
|---|---:|---:|---:|
| Nemotron accuracy | 114 | 20813 | 96.2% |
| Nemotron throughput | 28 | 21801 | 95.9% |

Startup measures launch through the HTTP health check. The second launch reused the first launch's checkpoint cache. Peak device memory comes from `nvidia-smi` samples every two seconds. Serving cost uses the instance's $0.761111/hour GPU-plus-disk rate and measured successful decisions per second. Startup, repeated attempts, and transfers appear in the separate experiment charges. Native decisions produce probability distributions in one read. This run reports no generation TTFT or decoded tokens per second.

The improved prompts preserved 32/32 NOUL decisions in both languages across layouts. Packing improved nDCG@5 by 0.0339 in English and 0.0478 in Hebrew, while house classification fell by 8.3 and 5.6 percentage points respectively. Mail eligibility stayed at 24/24 English and 23/24 Hebrew. For one-question short tasks, both layouts produced about 39 decisions/s at concurrency eight. For four-question short tasks, packing reduced steady serving cost from $5.42 to $3.14 per million decisions.

NVIDIA is US-based. The foundation uses Ministral lineage from France-based Mistral AI, and the BF16 checkpoint uses the OpenMDW 1.1 license. A disconnected OpenShift AI deployment can stage the pinned OCI image and model snapshot with the existing tokenizers and configuration files in an internal registry and storage. The benchmark verified the pinned image on Vast.ai. OpenShift security context, storage, and GPU operator integration were outside this run. [Pinned model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/tree/23d5cfcfa6df559b92b1d4be81c7d980055f829e)

## Spending and cleanup

The [cost report](cost.json) records posted Vast charges for all six rentals and the separate $1.42 reserve for unverified prior Hugging Face Jobs charges. The final rental bill covers both completed Nemotron layouts, the earlier Tev run, and the d1 activity stopped when the scope narrowed. Vast's ledger reports the combined rental charge. No new Tev or d1 metrics are included in this report. The controller confirmed every experiment rental was destroyed or absent, and the final account check returned zero active instances. [Final rental cleanup](cleanup.json)

The initial direct and proxy SSH attempts ended before evaluation. Two startup-job attempts exposed the unsupported top-level instruction field and the provider's log-line length constraint. The successful run used the revised local request format, provider startup control, and checksummed export over Vast HTTPS logs. The raw JSONL and the original archive allow independent recomputation with the matching [scoring script](../summarize_same_gpu.py). The historical Tev, d1, Jev and Gemma results and NVIDIA-hosted Nemotron data remain in the [comparison documentation](../../../docs/comparison.md).
