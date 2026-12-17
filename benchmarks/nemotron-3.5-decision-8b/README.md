# Nemotron 3.5 Decision 8B benchmark

The [Vast.ai benchmark report](results-vast-20261217/report.md) contains the same-GPU BF16 results and the original request records. The December 16 hosted checkpoint in `results-20261216/` separately preserves aggregates for 752 accepted text quality requests and four successful prefiltered email searches. Its request records, exact precision, layout, revision, and attributable billing are unavailable. See the [unified comparison](../../docs/comparison.md).

## Reproduce on local vLLM (preferred)

See [Nemotron deployment](../../docs/nemotron.md) and `replay_vllm.py`. This uses only the local vLLM server, with explicit accuracy or throughput attention layout, and retains the original archived runner. The hosted script below is preserved for historical reproducibility only; it is not required for local evaluation.

The original `four-model-data-20261026.zip` is included at the repository root.
On a Vast.ai rental, allow for earlier charges, model transfers, startup and cleanup when setting the remaining allowance.
Find a verified L40S offer and pass its ID and the fresh CLI search output to the campaign controller.

```sh
vastai search offers 'gpu_name=L40S num_gpus=1 verified=true direct_port_count>=1 rentable=true disk_space>=100 cuda_max_good>=13.2' \
  --storage 100 -o dph_total --limit 12 --raw > offers.json
python3 run_vast_campaign.py --offers offers.json --offer-id OFFER_ID --allowance REMAINING_USD
```

When SSH ports are unavailable, `run_vast_onstart.py offers.json OFFER_ID --allowance REMAINING_USD` uses Vast's startup command and its authenticated HTTPS logs. Both controllers start an external cleanup watchdog and verify the rental is absent when they finish. In either case, the vLLM server and benchmark client communicate over loopback inside one GPU container. The benchmark uses only the 752 matched text requests per configuration. The eight image requests are unsupported on this text-only Nemotron checkpoint.

For the A100 comparison, search for one verified 80 GB A100 with at least 150 GB of disk and CUDA 13.2 support. Pass `--a100 --include-controls` to `run_vast_onstart.py` to run both Nemotron layouts, Mammoth 27B, Tev1-4B, and Liquid d1-3B on that GPU. Omit `--include-controls` to finish after Mammoth. Mammoth uses its native slot-decision strategy. It receives the same text fixtures and instruction adaptation, with the Nemotron-only attention override omitted. Tev and d1 retain the original thinking-disabled option.

The pinned Nemotron serving image rejects the API's top-level `instructions` field. For both layouts, the client serializes that verbatim global instruction and the original evidence as separate fields in the state. The original individual questions, criteria, labels, ranking groups, and scoring rules stay intact. Baseline requests without a global instruction retain their original state shape. The global instruction's placement differs from the October control runs and the December hosted replay.

For an existing GPU host, mount the archive and benchmark scripts into the pinned image and invoke `run_same_gpu.sh ARCHIVE RESULTS IMAGE_DIGEST` inside it. It runs the Nemotron accuracy mode followed by the packed throughput mode. Add `nemotron-accuracy nemotron-throughput mammoth tev d1` to reproduce the A100 configuration order. After exporting the results, place each run's `requests.jsonl`, `summary.json`, and `provenance.json` directly under its configuration directory. Run `summarize_same_gpu.py ARCHIVE RESULTS --hourly-rate GPU_AND_DISK_USD_HOURLY` to regenerate the comparison CSVs from the raw responses, original fixture labels, and measured load windows. For the A100 results, include `--environment Vast_A100_vLLM`.

## Historical hosted replay

Use the repository's `four-model-data-20261026.zip`, Python 3.11+, and a fresh output directory. The script checks the archive digest and extracts only the original runner and text fixtures.

```sh
python3 replay.py four-model-data-20261026.zip prepared --prepare-only
# With NVIDIA_API_KEY set securely in the environment:
python3 replay.py four-model-data-20261026.zip run-001
```

Preparation verified locally: 376 original text cases × 2 prompt variants = 752 quality requests. Four image fixtures (8 requests) excluded because the [model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) specifies text/JSON input. Generation TTFT and decoded tokens/s are inapplicable: answers arrive together. The hosted adapter omits the chat-only thinking flag; the decision prompts, labels, hash ordering and workload loops are unchanged.

The suite includes English/Hebrew ranking (192 cases), house choice (72), NOUL (64), and synthetic client-mail eligibility (48), plus whole-mailbox searches with and without metadata prefiltering. Speed probes cover short/medium/long states, 1 or 4 questions and concurrency 1 or 8, with a warmup and a 2-second submission window per cell. See requests.jsonl, summary.json, quality.json, search_tasks.json and pipeline_search.json under the output directory's nemotron/ folder. Inspect failed rows and rate limits before comparing successful-only metrics. Use accuracy and nDCG@5 (higher better), E2E ms (lower better), decisions/s and reported input tokens/s (higher better). Use actual attributable charges / completed tasks for hosted cost; leave unknown if billing is unavailable.

Compare quality with the [October results](https://chatgpt.com/library?file_id=libfile_41c223cead448191b34041a5cdb03ea6&account_id=personal). Hosted E2E includes network time and throughput may reflect provider quotas. To compare hardware efficiency with Tev and d1, repeat on one L40S in BF16 with a co-located client and record the exact serving image and attention layout. NVIDIA documents a model-specific vLLM image; stock 0.32.0 support was not established here.
