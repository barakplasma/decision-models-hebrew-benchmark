# Tev and d1 deployment documentation

Copy `docs/` into your static documentation site. Start at `docs/index.md`. An optional MkDocs navigation file is included. No GPU resources are created by these files.

For Chainguard Hugo, follow `docs/hugo.md`. Build with `docker build -f Dockerfile.hugo -t tev-d1-docs:local .`.

December update: [Nemotron on local vLLM](docs/nemotron.md), [unified benchmark results](docs/comparison.md), and [replay code](benchmarks/nemotron-3.5-decision-8b/replay_vllm.py). Hosted quality is recorded separately from local performance.
