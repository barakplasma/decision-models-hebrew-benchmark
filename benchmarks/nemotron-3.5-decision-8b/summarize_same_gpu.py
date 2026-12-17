"""Rescore live request records using the frozen October fixtures."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import fmean, median
from zipfile import ZipFile

CONFIGS = ("nemotron-accuracy", "nemotron-throughput", "mammoth", "tev", "d1")


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def expected_cases(archive):
    with ZipFile(archive) as file:
        tasks = [t for name in ("fixture", "mailbox")
                 for t in json.loads(file.read(f"payload/{name}.json"))["tasks"]
                 if "image" not in t]
    expected = {task["id"]: task for task in tasks}
    if len(tasks) != 376 or len(expected) != 376:
        raise ValueError("Expected 376 unique original text cases")
    return expected


def predictions(records, fixtures):
    seen = set()
    for record in records:
        if record["phase"] != "quality":
            continue
        task = fixtures[record["id"]]
        key = record["id"], record["variant"]
        if key in seen or record["variant"] not in ("baseline", "improved"):
            raise ValueError(f"Unexpected quality row {key}")
        seen.add(key)
        for field in ("gold", "track", "lang", "query_id", "candidate_id", "category_group"):
            if task.get(field) != record.get(field):
                raise ValueError(f"Fixture mismatch in {key}, field {field}")
        if record["status"] != 200:
            yield record, None
            continue
        answer = record["response"]["answers"]["answer"]
        if "noul" in task["track"]:
            predicted = int(answer["noul"] < 0.5)
        elif task["track"] == "ranking":
            predicted = max(range(len(task["options"])),
                            key=lambda index: answer["probabilities"].get(str(index), 0))
        else:
            predicted = task["options"].index(answer["choice"])
        if predicted != record["predicted"]:
            raise ValueError(f"Recomputed prediction disagrees for {key}")
        yield record, predicted


def dcg(rows):
    return sum((2 ** row["gold"] - 1) / math.log2(position + 2)
               for position, row in enumerate(rows[:5]))


def quality_metrics(config, records, fixtures):
    grouped = defaultdict(list)
    rankings = defaultdict(list)
    totals = defaultdict(int)
    for fixture in fixtures.values():
        totals[(fixture["lang"], fixture["track"], fixture.get("category_group") or "")] += 1
    for record, predicted in predictions(records, fixtures):
        lang, variant, track = (record[k] for k in ("lang", "variant", "track"))
        subgroup = record.get("category_group") or ""
        grouped[(variant, lang, track, subgroup)].append((record, predicted))
        if track == "ranking":
            rankings[(variant, lang, record["query_id"])].append(record)
    track_rows = []
    by_language = defaultdict(dict)
    for (variant, lang, track, subgroup), group in sorted(grouped.items()):
        if track == "ranking":
            continue
        accepted = [(r, p) for r, p in group if p is not None]
        correct = sum(r["gold"] == p for r, p in accepted)
        track_rows.append(dict(configuration=config, variant=variant, language=lang,
                               track=track, category_group=subgroup,
                               expected=totals[(lang, track, subgroup)], attempted=len(group),
                               accepted=len(accepted), correct=correct,
                               accuracy=correct / len(accepted) if accepted else None))
    for row in track_rows:
        metrics = by_language[(row["variant"], row["language"])]
        counts = metrics.setdefault(row["track"], [0, 0])
        counts[0] += row["correct"]
        counts[1] += row["accepted"]
    ranking_rows = []
    for (variant, lang, query_id), group in sorted(rankings.items()):
        accepted = [r for r in group if r["status"] == 200]
        ideal = sorted(accepted, key=lambda row: -row["gold"])
        order = sorted(accepted, key=lambda row: (-row["response"]["answers"]["answer"]["score"],
                                                   row["candidate_id"]))
        expected = sum(t.get("query_id") == query_id and t["lang"] == lang
                       for t in fixtures.values())
        score = dcg(order) / dcg(ideal) if dcg(ideal) else None
        ranking_rows.append(dict(configuration=config, variant=variant, language=lang, query_id=query_id,
                                 expected=expected, accepted=len(accepted), ndcg5=score))
        if score is not None:
            by_language[(variant, lang)].setdefault("ndcg", []).append(score)
    return track_rows, ranking_rows, by_language


def search_metrics(config, run, records):
    rows = []
    for phase, filename in (("full_search", "search_tasks.json"), ("pipeline_search", "pipeline_search.json")):
        path = run / filename
        if not path.exists():
            continue
        for workflow in json.loads(path.read_text()):
            variant = workflow.get("variant", "decomposed")
            candidates = [r for r in records if r["phase"] == phase and r["variant"] == variant
                          and r["lang"] == workflow["lang"] and r["mail_query"] == workflow["query"]]
            eligible = [r for r in candidates if r["status"] == 200
                        and r["response"]["answers"]["answer"]["noul"] >= 0.5]
            latest = max(eligible, key=lambda row: row["timestamp"])["mail_id"] if eligible else None
            expected = workflow.get("candidates", workflow.get("model_calls"))
            if latest != workflow["latest"] or len(candidates) != expected:
                raise ValueError(f"Recomputed {phase} disagrees for {config}/{variant}/{workflow['lang']}")
            rows.append(dict(configuration=config, phase=phase, variant=variant, language=workflow["lang"],
                             query=workflow["query"], latest=latest, gold=workflow["gold"],
                             correct=latest == workflow["gold"], model_calls=len(candidates),
                             e2e_ms=workflow["e2e_ms"], failed=workflow["failed"]))
    return rows


def verify_serving(config, records, windows, rate):
    load = defaultdict(list)
    for row in records:
        if row["phase"].startswith("load:"):
            load[row["phase"]].append(row)
    rows = []
    for window in windows:
        length, questions, concurrency = (window[k] for k in ("length", "questions", "concurrency"))
        batch = load[f"load:{length}:q{questions}:c{concurrency}"]
        ok = [r for r in batch if r["status"] == 200]
        latency = sorted(r["e2e_ms"] for r in ok)
        decisions = sum(r["question_count"] for r in ok)
        elapsed = window["elapsed_s"]
        if len(batch) != window["requests"] or len(ok) != window["successful"]:
            raise ValueError(f"Request and run counts disagree for {config}/{length}/{questions}/{concurrency}")
        if not math.isclose(decisions / elapsed, window["decisions_s"]):
            raise ValueError(f"Decision throughput disagrees for {config}/{length}/{questions}/{concurrency}")
        def percentile(percent):
            return latency[min(len(latency) - 1, int(percent * len(latency)))] if latency else None
        rows.append(dict(configuration=config, length=length, questions=questions, concurrency=concurrency,
                         elapsed_s=elapsed, requests=len(batch), succeeded=len(ok), errors=len(batch) - len(ok),
                         decisions=decisions, requests_s=len(ok) / elapsed, decisions_s=decisions / elapsed,
                         input_tokens_s=sum(r["usage"].get("input_tokens", 0) for r in ok) / elapsed,
                         median_ms=median(latency) if latency else None, p95_ms=percentile(0.95),
                         p99_ms=percentile(0.99),
                         usd_per_million=rate * 1_000_000 * elapsed / 3600 / decisions if decisions else None))
    return rows


def hardware_metrics(config, run):
    gpu_path = run / "gpu.csv"
    startup_path = run / "startup_seconds.txt"
    if not gpu_path.exists():
        return []
    startup = int(startup_path.read_text()) if startup_path.exists() else None
    with gpu_path.open() as file:
        samples = []
        for row in list(csv.reader(file))[1:]:
            if len(row) != 4:
                continue
            timestamp, used, total, util = (field.strip() for field in row)
            samples.append((datetime.strptime(timestamp, "%Y/%m/%d %H:%M:%S.%f"),
                            int(used.removesuffix(" MiB")), int(total.removesuffix(" MiB")),
                            int(util.removesuffix(" %"))))
    if not samples:
        return []
    active = [sample for sample in samples
              if startup is not None and (sample[0] - samples[0][0]).total_seconds() >= startup]
    return [dict(configuration=config, startup_seconds=startup, observed_samples=len(samples),
                 serving_samples=len(active), gpu_total_mib=samples[0][2],
                 peak_gpu_used_mib=max(s[1] for s in samples),
                 serving_peak_gpu_used_mib=max((s[1] for s in active), default=None),
                 serving_mean_gpu_utilization_pct=fmean(s[3] for s in active) if active else None)]


def summarize(archive, directory, hourly_rate, environment="Vast_L40S_vLLM"):
    fixtures = expected_cases(archive)
    unified, quality, ranking, serving, search, hardware = [], [], [], [], [], []
    for config in CONFIGS:
        run = directory / config
        hardware += hardware_metrics(config, run)
        raw = run / "requests.jsonl"
        if not raw.exists():
            continue
        with raw.open() as file:
            records = [json.loads(line) for line in file]
        metrics, ranks, by_language = quality_metrics(config, records, fixtures)
        quality += metrics
        ranking += ranks
        search += search_metrics(config, run, records)
        summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
        windows = verify_serving(config, records, summary.get("serving", []), hourly_rate)
        serving += windows
        provenance = json.loads((run / "provenance.json").read_text())
        for (variant, lang), row in sorted(by_language.items()):
            def accuracy(track):
                correct, accepted = row.get(track, [0, 0])
                return correct / accepted if accepted else None
            ndcg = row.get("ndcg", [])
            for_window = [w for w in windows if w["length"] == "short" and w["questions"] == 1]
            short = {w["concurrency"]: w for w in for_window}
            unified.append(dict(configuration=config, model=provenance["model"], environment=environment,
                                precision="BF16", layout=provenance["layout"], variant=variant, language=lang,
                                noul_accuracy=accuracy("noul"), mail_accuracy=accuracy("mail_noul"),
                                category_accuracy=accuracy("category"), ndcg5=fmean(ndcg) if ndcg else None,
                                ranking_queries=len(ndcg), quality_expected=188,
                                quality_accepted=sum(m["accepted"] for m in metrics if
                                                     m["variant"] == variant and m["language"] == lang)
                                + sum(m["accepted"] for m in ranks if
                                      m["variant"] == variant and m["language"] == lang),
                                short_c1_median_ms=short.get(1, {}).get("median_ms"),
                                short_c8_decisions_s=short.get(8, {}).get("decisions_s"),
                                short_c8_usd_per_million=short.get(8, {}).get("usd_per_million")))
    for name, rows in (("unified", unified), ("quality", quality), ("ranking", ranking),
                       ("serving", serving), ("email-search", search), ("hardware", hardware)):
        write_csv(directory / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--hourly-rate", required=True, type=float)
    parser.add_argument("--environment", default="Vast_L40S_vLLM")
    args = parser.parse_args()
    summarize(args.archive, args.directory, args.hourly_rate, args.environment)
