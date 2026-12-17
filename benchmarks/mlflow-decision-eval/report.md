# Decision benchmark comparison

The historical rows below are from the saved A100 run on one physical A100 80 GB with BF16 and vLLM. Quality uses the October improved prompts. Latency is the short single-question concurrency-1 median and throughput is short single-question concurrency-8 decisions/s. They use small two-second load windows.

| Model | English / Hebrew NOUL | English / Hebrew nDCG@5 | Median ms | Decisions/s |
|---|---:|---:|---:|---:|
| Nemotron accuracy | 100% / 100% | 0.9477 / 0.9393 | 40.4 | 33.0 |
| Nemotron throughput | 100% / 100% | 0.9858 / 0.9871 | 40.4 | 32.8 |
| Mammoth 27B | 100% / 100% | 0.9724 / 0.9838 | 135.1 | 9.5 |
| Tev1-4B | 100% / 100% | 0.9402 / 0.9288 | 45.6 | 65.1 |
| Liquid d1-3B | 100% / 75% | 0.9144 / 0.8781 | 23.5 | 118.0 |

| New benchmark | Nemotron | Mammoth | Tev | d1 |
|---|---|---|---|---|
| When2Call, 300 selected cases | Pending | Pending | Pending | Pending |
| EvalSafe O*NET, 300 selected cases | Pending | Pending | Pending | Pending |

The historical results and new dataset scores measure different tasks. When2Call has published answer classes. EvalSafe uses model-generated reference consensus, not human-verified ground truth. Selected data and historical rows are in `evaluation.sqlite`; the original A100 raw records remain in `../nemotron-3.5-decision-8b/results-vast-a100-20261217/`. The new results are pending GPU execution.
