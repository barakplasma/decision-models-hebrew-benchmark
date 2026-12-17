# Decision benchmark comparison

The historical rows below are from the saved A100 run on one physical A100 80 GB with BF16 and vLLM. Quality uses the October improved prompts. Latency is the short single-question concurrency-1 median and throughput is short single-question concurrency-8 decisions/s. They use small two-second load windows.

| Model | English / Hebrew NOUL | English / Hebrew nDCG@5 | Median ms | Decisions/s |
|---|---:|---:|---:|---:|
| Nemotron accuracy | 100% / 100% | 0.9477 / 0.9393 | 40.4 | 33.0 |
| Nemotron throughput | 100% / 100% | 0.9858 / 0.9871 | 40.4 | 32.8 |
| Mammoth 27B | 100% / 100% | 0.9724 / 0.9838 | 135.1 | 9.5 |
| Tev1-4B | 100% / 100% | 0.9402 / 0.9288 | 45.6 | 65.1 |
| Liquid d1-3B | 100% / 75% | 0.9144 / 0.8781 | 23.5 | 118.0 |

The new runs share one NVIDIA A100 80GB PCIe (GPU `e1ea58a1-74a9-2db4-bdf3-20dfdb412d3f`) and the same pinned vLLM image. This is a different physical A100 from the historical run above. The new runs use BF16, a 12,288-token context and concurrency 8; model revisions and the image digest are recorded in MLflow.

| New benchmark | Nemotron | Tev | d1 |
|---|---|---|---|
| When2Call, 300 selected cases | 89.7% / 90.10 | 65.3% / 71.32 | 84.7% / 87.00 |
| EvalSafe O*NET, 300 selected cases | 85.0% / 87.11 | 71.7% / 75.91 | 69.0% / 73.98 |

New benchmark cells show exact agreement / mean decision score (0–100). Nemotron completed all 300 cases per dataset with zero request errors. Tev and d1 each returned HTTP 400 for the same seven EvalSafe cases, which are counted as incorrect and assigned zero decision score above; all seven have 32 or 33 choices. The current run used the server’s default log-probability limit, which is a likely cause. Mammoth was stopped during startup at the user’s request; there is no new Mammoth score.

For a like-for-like comparison, these scores use the 293 EvalSafe cases answered by all completed models (and exclude the same seven cases from every model):

| Model | Exact agreement | Decision score |
|---|---:|---:|
| Nemotron | 85.0% | 87.22 |
| Tev | 73.4% | 77.73 |
| d1 | 70.6% | 75.75 |

The observed Vast credit decrease across this campaign and its startup attempts was approximately $1.07; provider billing may settle later. The historical results and new dataset scores measure different tasks. When2Call has published answer classes. EvalSafe uses model-generated reference consensus, not human-verified ground truth. Selected data and historical rows are in `evaluation.sqlite`; the original A100 raw records remain in `../nemotron-3.5-decision-8b/results-vast-a100-20261217/`. MLflow traces for imported runs replay the actual saved outputs; the original per-request latency is recorded in each output as `elapsed_ms`, while the replay trace duration is not GPU inference latency.
