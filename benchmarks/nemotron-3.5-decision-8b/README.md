# Nemotron 3.5 Decision 8B — 2026-12-16

**Hosted quality checkpoint complete; local vLLM benchmark pending.** The initial unauthenticated attempt returned HTTP 401. A subsequent commit (`dff74a4`) preserved aggregate results for 752/752 accepted text quality requests and 4/4 prefiltered email searches. The original request-level output, full-search/load results, exact hosted precision/layout/revision and attributable billing are not present in the repository. No local GPU results are established. See [unified comparison](../../docs/comparison.md).

## Reproduce on local vLLM (preferred)

See [Nemotron deployment](../../docs/nemotron.md) and `replay_vllm.py`. This uses only the local vLLM server, with explicit accuracy or throughput attention layout, and retains the original archived runner. The hosted script below is preserved for historical reproducibility only; it is not required for local evaluation.

## Historical hosted replay

Download [four-model-data-20261026.zip](https://chatgpt.com/library?file_id=libfile_4449787fce7081919e38587d5a80c480&account_id=personal) from the original account. Use Python 3.11+ and a fresh output directory. The script checks the archive digest and extracts only the original runner and text fixtures.

```sh
python3 replay.py four-model-data-20261026.zip prepared --prepare-only
# With NVIDIA_API_KEY set securely in the environment:
python3 replay.py four-model-data-20261026.zip run-001
```

Preparation verified locally: 376 original text cases × 2 prompt variants = 752 quality requests. Four image fixtures (8 requests) excluded because the [model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) specifies text/JSON input. Generation TTFT and decoded tokens/s are inapplicable: answers arrive together. The hosted adapter omits the chat-only thinking flag; the decision prompts, labels, hash ordering and workload loops are unchanged.

The suite includes English/Hebrew ranking (192 cases), house choice (72), NOUL (64), and synthetic client-mail eligibility (48), plus whole-mailbox searches with and without metadata prefiltering. Speed probes cover short/medium/long states, 1 or 4 questions and concurrency 1 or 8, with a warmup and a 2-second submission window per cell. See requests.jsonl, summary.json, quality.json, search_tasks.json and pipeline_search.json under the output directory's nemotron/ folder. Inspect failed rows and rate limits before comparing successful-only metrics. Use accuracy and nDCG@5 (higher better), E2E ms (lower better), decisions/s and reported input tokens/s (higher better). Use actual attributable charges / completed tasks for hosted cost; leave unknown if billing is unavailable.

Compare quality with the [October results](https://chatgpt.com/library?file_id=libfile_41c223cead448191b34041a5cdb03ea6&account_id=personal). Hosted E2E includes network time and throughput may reflect provider quotas. To compare hardware efficiency with Tev and d1, repeat on one L40S in BF16 with a co-located client and record the exact serving image and attention layout. NVIDIA documents a model-specific vLLM image; stock 0.32.0 support was not established here.
