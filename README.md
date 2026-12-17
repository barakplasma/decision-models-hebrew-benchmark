# Decision models on vLLM

This repository contains deployment guides and benchmark results for NVIDIA Nemotron 3.5 Decision 8B, Base Labs Mammoth 27B, Together Tev1-4B, and LiquidAI d1-3B. It also contains an MLflow evaluation for selected When2Call and EvalSafe O*NET questions.

The [benchmark comparison](docs/comparison.md) summarizes the completed runs. The [MLflow report](benchmarks/mlflow-decision-eval/report.md) combines the historical results with slots for the new evaluations. **The When2Call and EvalSafe model runs are pending.**

## View the documentation as a website

Install and start Docker, then run the following commands in a terminal:

```sh
git clone https://github.com/barakplasma/tev-d1-vllm-docs.git
cd tev-d1-vllm-docs
git switch eval/mlflow-decision-benchmarks
docker build -f Dockerfile.hugo -t decision-docs .
docker run --rm -p 127.0.0.1:8080:8080 decision-docs
```

Open **http://localhost:8080/** in your browser. The completed benchmark comparison is at **http://localhost:8080/comparison/**. Leave the terminal running while you browse, and press **Ctrl+C** to stop the site.

If port 8080 is in use, change the run command to `docker run --rm -p 127.0.0.1:8085:8080 decision-docs` and open **http://localhost:8085/**. Building and viewing the site needs no GPU. For deployment, offline image preparation, and Hugo details, see [Build and host with Chainguard Hugo](docs/hugo.md).

The website is built from `docs/`. The MLflow report is available as [Markdown on this branch](benchmarks/mlflow-decision-eval/report.md) and is not currently included in the website build.

## Completed benchmark results

The December 17 A100 run tested all five configurations on the same physical A100 80 GB using BF16 and vLLM. Each completed 752 text quality requests. The table uses the improved prompt variant. Latency is for one short question at concurrency 1. Throughput is for one short question at concurrency 8.

| Model | English / Hebrew NOUL | English / Hebrew nDCG@5 | Median latency | Decisions/s |
|---|---:|---:|---:|---:|
| Nemotron accuracy layout | 100% / 100% | 0.9477 / 0.9393 | 40.4 ms | 33.0 |
| Nemotron throughput layout | 100% / 100% | 0.9858 / 0.9871 | 40.4 ms | 32.8 |
| Mammoth 27B | 100% / 100% | 0.9724 / 0.9838 | 135.1 ms | 9.5 |
| Tev1-4B | 100% / 100% | 0.9402 / 0.9288 | 45.6 ms | 65.1 |
| Liquid d1-3B | 100% / 75% | 0.9144 / 0.8781 | 23.5 ms | 118.0 |

The suite uses 376 text cases with baseline and improved prompts. The load cells use a two-second submission window. Results are screening measurements; see the full report for the request format adaptation, context lengths, latency percentiles, costs, and limitations.

- [A100 report and raw request records](benchmarks/nemotron-3.5-decision-8b/results-vast-a100-20261217/report.md)
- [L40S Nemotron report](benchmarks/nemotron-3.5-decision-8b/results-vast-20261217/report.md)
- [Historical and hosted comparison](docs/comparison.md)
- [Original October archive](four-model-data-20261026.zip)

## New MLflow evaluation

The branch includes a SQLite MLflow tracking database at [evaluation.sqlite](benchmarks/mlflow-decision-eval/evaluation.sqlite). It contains 300 selected When2Call questions, 300 selected EvalSafe O*NET questions, and historical aggregate measurements. EvalSafe's references are model-generated consensus labels. The selected datasets and their revisions are recorded in [manifest.json](benchmarks/mlflow-decision-eval/manifest.json).

To inspect the database locally, use Python 3.11 or newer:

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r benchmarks/mlflow-decision-eval/requirements.txt
mlflow server --backend-store-uri sqlite:///benchmarks/mlflow-decision-eval/evaluation.sqlite --host 127.0.0.1 --port 5000
```

Open **http://127.0.0.1:5000/**. Press **Ctrl+C** to stop the server. The new evaluations have not yet been run, so their report entries remain pending. The database can change when MLflow runs or datasets are edited. Stop the server and evaluation clients before committing it.

For the local vLLM client, scoring, dataset selection, and usage, see [Decision evaluations with MLflow and SQLite](benchmarks/mlflow-decision-eval/README.md). The evaluation client does not rent a GPU or enforce a budget.

## Deploy and reproduce

- [Nemotron on vLLM](docs/nemotron.md)
- [Tev1-4B deployment](docs/tev.md)
- [Liquid d1-3B deployment](docs/d1.md)
- [Decision API examples](docs/decision-api.md)
- [Operations and troubleshooting](docs/operations.md)
- [Benchmark reproduction and Vast.ai controller](benchmarks/nemotron-3.5-decision-8b/README.md)

Model serving and live evaluations require compatible GPU resources. Review the benchmark instructions and cost controls before starting a paid instance.

## Repository layout

| Path | Contents |
|---|---|
| `docs/` | Documentation site source and deployment guides |
| `hugo/` and `Dockerfile.hugo` | Hugo site configuration, templates, and container build |
| `benchmarks/nemotron-3.5-decision-8b/` | Completed local and hosted results, raw records, and reproduction scripts |
| `benchmarks/mlflow-decision-eval/` | MLflow client, SQLite database, fixed dataset subsets, and report |
| `four-model-data-20261026.zip` | Original October fixtures and historical results |
