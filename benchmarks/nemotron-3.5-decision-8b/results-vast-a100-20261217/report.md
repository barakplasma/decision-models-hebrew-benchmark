# Decision-model benchmark on one A100 80 GB

Measured December 17, 2026 on Vast.ai instance **66412598**, machine **160730**. The GPU was an NVIDIA A100 80 GB PCIe with 81,920 MiB of visible memory. The experiment pinned the linux/amd64 vLLM image to `sha256:63551efc48aedc623bfc6e9fbb99a5d6a4db385aed8e50b10a5f425b5af51979`, vLLM `0.35.0rc1.dev724+g910d7541d`, and Torch `2.14.0+cu132`. The full hardware and software identifiers are in the recorded runtime manifest.

| Checkpoint | Revision |
|---|---|
| `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` | `23d5cfcfa6df559b92b1d4be81c7d980055f829e` |
| `baselabs/mammoth-1` | `858aab610d4d124315ebf72d2f36c5e7341f758f` |
| `togethercomputer/Tev1-4B-experimental` | `0b7becf017daa0e5eb222f8ce7483c8c8259c52f` |
| `LiquidAI/d1-3B` | `051bcc464b01b9f92942b364d9586b0ef5912432` |

The replay uses the same 376 frozen October text cases with baseline and improved variants, which gives 752 text requests per configuration. It preserves the original labels and scoring. Each model runs in BF16 behind native vLLM `POST /v1/systemone`, with a co-located HTTP client, a 12,288-token context and batch cap, eight maximum concurrent sequences, eager execution, and prefix caching disabled. Each load cell uses the original single warmup and two-second submission window, followed by in-flight completion. Four-question cells repeat the same question under four IDs. The eight image requests are outside this matched text comparison.

The client passes the original global guidance and evidence as separate state fields. Nemotron and Mammoth reject a top-level global instruction on this build. The same placement is used for the controls, which retain the original thinking-disabled chat-template option. Only Nemotron takes an attention-layout override. Mammoth, Tev, and d1 use the decision strategy selected for their pinned checkpoint. [vLLM structured decision models](https://github.com/vllm-project/vllm/blob/910d7541d864bc0c637d19e4561fb54c2a25393b/docs/models/structured_decisions_models.md)
## Live quality on the improved prompts

| Configuration | NOUL EN / HE | Mail eligibility EN / HE | Houses EN / HE | nDCG@5 EN / HE |
|---|---:|---:|---:|---:|
| Nemotron accuracy | 100.0% / 100.0% | 100.0% / 95.8% | 88.9% / 86.1% | 0.9477 / 0.9393 |
| Nemotron throughput | 100.0% / 100.0% | 100.0% / 95.8% | 80.6% / 80.6% | 0.9858 / 0.9871 |
| Mammoth 27B | 100.0% / 100.0% | 100.0% / 100.0% | 86.1% / 83.3% | 0.9724 / 0.9838 |
| Tev1-4B | 100.0% / 100.0% | 87.5% / 83.3% | 75.0% / 75.0% | 0.9402 / 0.9288 |
| Liquid d1-3B | 100.0% / 75.0% | 95.8% / 58.3% | 72.2% / 63.9% | 0.9144 / 0.8781 |

## Live short-state HTTP performance

| Configuration | q1 c1 median / p95 / p99 ms | q1 c8 decisions/s | q1 c8 USD/M | q4 c8 median / p95 / p99 ms | q4 c8 decisions/s | q4 c8 USD/M |
|---|---:|---:|---:|---:|---:|---:|
| Nemotron accuracy | 40.4 / 41.1 / 41.9 | 33.0 | 11.58 | 963.6 / 966.2 / 966.7 | 33.1 | 11.52 |
| Nemotron throughput | 40.4 / 41.0 / 41.1 | 32.8 | 11.66 | 564.0 / 568.5 / 568.9 | 56.3 | 6.79 |
| Mammoth 27B | 135.1 / 139.4 / 139.4 | 9.5 | 40.27 | 2991.2 / 3565.7 / 3565.7 | 9.4 | 40.82 |
| Tev1-4B | 45.6 / 46.7 / 47.1 | 65.1 | 5.86 | 401.0 / 410.3 / 445.9 | 77.8 | 4.91 |
| Liquid d1-3B | 23.5 / 24.2 / 25.6 | 118.0 | 3.24 | 234.5 / 266.7 / 269.8 | 130.3 | 2.93 |

## Four-question Nemotron throughput at concurrency 8

| Input state | Accuracy decisions/s | Packed decisions/s | Speedup | Accuracy median ms | Packed median ms |
|---|---:|---:|---:|---:|---:|
| Short | 33.14 | 56.26 | 1.70× | 963.6 | 564.0 |
| Medium | 15.12 | 37.91 | 2.51× | 2110.2 | 838.4 |
| Long | 3.81 | 12.91 | 3.39× | 5772.3 | 2471.6 |

## Live English and Hebrew email search

| Configuration | Full baseline | Full improved | Metadata prefilter |
|---|---:|---:|---:|
| Nemotron accuracy | 2/4 | 3/4 | 4/4 |
| Nemotron throughput | 3/4 | 3/4 | 4/4 |
| Mammoth 27B | 2/4 | 4/4 | 4/4 |
| Tev1-4B | 0/4 | 0/4 | 4/4 |
| Liquid d1-3B | 1/4 | 1/4 | 4/4 |

## Model launch and GPU measurements

| Configuration | Startup seconds | Peak GPU MiB | Mean GPU utilization after startup |
|---|---:|---:|---:|
| Nemotron accuracy | 199 | 20823 | 97.2% |
| Nemotron throughput | 34 | 20703 | 96.9% |
| Mammoth 27B | 651 | 79955 | 99.3% |
| Tev1-4B | 217 | 80381 | 88.9% |
| Liquid d1-3B | 128 | 80679 | 85.9% |

All models ran on Vast instance 66412598 and machine 160730. The container was recycled between Mammoth and the controls. The continuation checked GPU UUID `GPU-039e6fd2-885a-9345-2972-1b737eae68f6` before running Tev and d1. The original results were exported before recycling. Vast posted $1.103 in instance charges at the final check and confirmed the instance was destroyed. The extension had a separate $1 cap. The costs above use the $1.375/hour rate and measured steady-state throughput. The two-second load windows are short screening measurements. [Cleanup record](cleanup.json) · [Raw-data verification](verification.json)

The peak GPU memory samples include vLLM's reserved cache and should not be read as model-weight size. Startup includes checkpoint downloads when uncached. Native decision calls return probability distributions, so generation TTFT and decode throughput are not reported.
