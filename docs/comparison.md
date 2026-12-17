# Decision model comparison

## A100 matched comparison

The December 17 A100 run replayed both Nemotron layouts, Mammoth 27B, Tev1-4B, and Liquid d1-3B on the same physical A100 80 GB. All five configurations completed 752 text requests. The [full report and request records](https://github.com/barakplasma/tev-d1-vllm-docs/tree/main/benchmarks/nemotron-3.5-decision-8b/results-vast-a100-20261217) include both prompt variants, ranking, search, latency percentiles, and serving cost.

| Configuration | English / Hebrew NOUL | English / Hebrew nDCG@5, improved | Short q1 c1 median | Short q1 c8 decisions/s |
|---|---:|---:|---:|---:|
| Nemotron accuracy | 100% / 100% | 0.9477 / 0.9393 | 40.4 ms | 33.0 |
| Nemotron throughput | 100% / 100% | 0.9858 / 0.9871 | 40.4 ms | 32.8 |
| Mammoth 27B | 100% / 100% | 0.9724 / 0.9838 | 135.1 ms | 9.5 |
| Tev1-4B | 100% / 100% | 0.9402 / 0.9288 | 45.6 ms | 65.1 |
| Liquid d1-3B | 100% / 75% | 0.9144 / 0.8781 | 23.5 ms | 118.0 |

## December 17 local Nemotron results

Both BF16 layouts completed 752 of 752 text quality requests on the same Vast.ai L40S. The eight image requests are unsupported. The original baseline and improved prompt variants, raw requests, scoring, and 24 serving measurements are available in the [local Nemotron report](https://github.com/barakplasma/tev-d1-vllm-docs/blob/main/benchmarks/nemotron-3.5-decision-8b/results-vast-20261217/report.md).

| Layout | English / Hebrew NOUL | English / Hebrew houses, improved | English / Hebrew nDCG@5, improved | Short four-question decisions/s at concurrency 8 | USD per million short four-question decisions |
|---|---:|---:|---:|---:|---:|
| Accuracy | 100% / 100% | 88.9% / 86.1% | 0.9477 / 0.9393 | 39.01 | 5.42 |
| Throughput | 100% / 100% | 80.6% / 80.6% | 0.9815 / 0.9871 | 67.35 | 3.14 |

Packing improved throughput by 1.73×, 2.37× and 3.45× for short, medium and long four-question states at concurrency eight. Single-question short throughput held at approximately 39 decisions per second. Both layouts got all four prefiltered email searches right. Packed mode got three of four full searches right with either prompt variant. Accuracy mode got two of four.

## Historical local and hosted quality on the October fixtures

Improved prompt variant, same text case definitions (32 NOUL, 24 mail eligibility, 36 house cases and 96 ranking candidates across eight queries per language).

| Model | Evidence / runtime | English NOUL | Hebrew NOUL | English mail | Hebrew mail | English nDCG@5 | Hebrew nDCG@5 |
|---|---|---:|---:|---:|---:|---:|---:|
| Tev1-4B | Oct 26, local L40S vLLM BF16 | 100% | 100% | 87.5% | 87.5% | 0.9603 | 0.9388 |
| Liquid d1-3B | Oct 26, local L40S vLLM BF16 | 87.5% | 75% | 91.7% | 50% | 0.9404 | 0.8967 |
| Nemotron 3.5 Decision 8B | Dec 16, NVIDIA hosted, precision/layout unknown | 100% | 100% | 95.8% | 95.8% | 0.9858 | 0.9815 |

Nemotron ties Tev on yes/no, improves Hebrew mail eligibility from 21/24 to 23/24, and improves Hebrew nDCG@5 by 0.04276. English nDCG improves by 0.02554. Its category accuracy is 28/36 in both languages versus Tev's 26/36 and d1's 28/36 English and 24/36 Hebrew. The hosted checkpoint has 752/752 accepted text cases across both variants and 4/4 prefiltered searches; baseline vs improved results are preserved in the benchmark CSVs. These are small synthetic screening sets, with repeated cases. No statistical generalization is established.

| Model and L40S run | Developer / foundation | Short q1 c1 median E2E | Short q1 c8 decisions/s | GPU and disk USD / million |
|---|---|---:|---:|---:|
| Tev1-4B, Oct 26 | US / Qwen (China) | 50.1 ms | 65.1 | 2.01 |
| d1-3B, Oct 26 | US / Liquid LFM (US) | 19.5 ms | 133.2 | 0.98 |
| Nemotron 8B accuracy, Dec 17 | US / NVIDIA diffusion, Ministral lineage (France) | 42.0 ms | 38.8 | 5.45 |
| Nemotron 8B throughput, Dec 17 | US / NVIDIA diffusion, Ministral lineage (France) | 42.2 ms | 38.7 | 5.46 |

The October runs used $0.47/hour and the December L40S run used $0.7611/hour. The runs used different vLLM builds and ran on separate rentals.

The hosted prefiltered workflow took 2.63–3.57 s, including HTTP and provider overhead; it is not comparable with co-located GPU serving time. No hosted charge, local speed, model revision, precision or attention mode was recovered for the December run. Do not use its quality as proof of BF16 local quality.

### Earlier October 24 A100 reference (different ranking fixture coverage)

| Model | English NOUL | Hebrew NOUL | English / Hebrew nDCG@5 | A100 c8 decisions/s |
|---|---:|---:|---:|---:|
| Jev-Omni (Gemma 4 12B) | 100% | 100% | 0.935 / 0.915 | 28.4 (experimental adapter) |
| Gemma 4 12B IT | 100% | 87.5% | 0.922 / 0.928 | 38.3 |

These are from the earlier seven-qualifying-query evaluation, not the eight-query October 26/December replay. Jev reference quality uses the publisher classifier; the vLLM adapter failed probability parity. Do not rank its speed against L40S or combine its quality with the adapter's latency as one certified deployment.

The historical d1 results provide a speed and vision reference. The local Nemotron run above verifies the pinned BF16 checkpoint for text decisions. A replacement decision also depends on your workload's mix of classification, ranking, and image inputs.

Sources: [December checkpoint](https://github.com/barakplasma/tev-d1-vllm-docs/tree/dff74a4b5f656411e65abb8367009682dd0220ad/benchmarks/nemotron-3.5-decision-8b/results-20261216), [October archive](https://chatgpt.com/library?file_id=libfile_4449787fce7081919e38587d5a80c480&account_id=personal), [NVIDIA model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16).
