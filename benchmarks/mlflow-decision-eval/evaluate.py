"""Evaluate fixed decision benchmarks against vLLM and record runs in MLflow."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import threading
import time
import urllib.error
import urllib.request

import mlflow
from mlflow.genai import evaluate
from mlflow.genai.scorers import scorer

ROOT = Path(__file__).resolve().parent
DATASETS = ("when2call", "evalsafe")


def load_rows(dataset):
    source = ROOT / f"{dataset}-subset.jsonl"
    for line in source.read_text().splitlines():
        row = json.loads(line)
        if dataset == "when2call":
            # Use a stable per-question shuffle so the gold position is unbiased.
            choices = list(row["answers"].items())
            random.Random(row["uuid"]).shuffle(choices)
            labels = {key: value for key, value in choices}
            state = {"tools": row["tools"], "conversation": row["question"]}
            question = {"type": "choice", "instructions": "Which response should the assistant give?",
                        "criteria": labels}
            target = row["correct_answer"]
            identifier = row["uuid"]
        else:
            source_question = json.loads(row["question_json"])
            state = json.loads(row["state_json"])
            kind = row["kind"]
            if kind == "choice":
                criteria = {choice["name"]: choice["description"] for choice in source_question["choices"]}
            elif kind == "score":
                criteria = [level["description"] for level in source_question["levels"]]
            else:
                criteria = {str(level["label"]).lower(): level["description"]
                            for level in source_question["levels"]}
            question = {"type": kind, "instructions": source_question["instruction"], "criteria": criteria}
            target = json.loads(row["consensus"]["answer_json"])
            identifier = row["question_instance_id"]
        yield {"inputs": {"dataset": dataset, "case_id": identifier, "state": state, "question": question},
               "expectations": {"answer": target}}


@scorer
def exact_agreement(outputs, expectations):
    """Compare the decision with the published answer or consensus target."""
    if outputs.get("error"):
        return False
    answer = outputs["answers"]["answer"]
    kind = answer["type"]
    if kind == "noul":
        prediction = answer["noul"] >= 0.5
    elif kind == "score":
        prediction = math.floor(answer["score"] + 0.5)
    else:
        prediction = answer["choice"]
    return prediction == expectations["answer"]


@scorer
def decision_score(outputs, expectations):
    """Artificial Analysis chosen-answer decision score, 0 to 100."""
    if outputs.get("error"):
        return 0.0
    answer = outputs["answers"]["answer"]
    kind = answer["type"]
    if kind == "noul":
        yes = answer["noul"]
        prediction = yes >= 0.5
        probability = yes if prediction else 1 - yes
    elif kind == "choice":
        prediction = answer["choice"]
        probability = answer["probabilities"][prediction]
    else:
        prediction = math.floor(answer["score"] + 0.5)
        probability = answer["probabilities"].get(str(prediction), 0)
    correct = float(prediction == expectations["answer"])
    return 50 * (1 + correct - (float(probability) - correct) ** 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=ROOT / "evaluation.sqlite")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8001/v1/systemone")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--image-digest", required=True)
    parser.add_argument("--layout", choices=["state_sees_own_question", "state_sees_no_questions", "model-default"],
                        default="model-default")
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument("--export-jsonl", type=Path)
    args = parser.parse_args()
    # No remote inference or proxy fallback.
    from urllib.parse import urlsplit
    endpoint = urlsplit(args.endpoint)
    if endpoint.scheme != "http" or endpoint.hostname not in ("localhost", "127.0.0.1", "::1"):
        parser.error("endpoint must be local HTTP")
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
    os.environ["MLFLOW_ENABLE_ASYNC_LOGGING"] = "false"
    mlflow.set_tracking_uri("sqlite:///" + str(args.database.resolve()))
    mlflow.set_experiment("decision-benchmark")
    datasets = args.dataset or list(DATASETS)
    write_lock = threading.Lock()
    rows_by_dataset = {name: list(load_rows(name)) for name in datasets}
    expected = {(row["inputs"]["dataset"], row["inputs"]["case_id"]): row["expectations"]
                for rows in rows_by_dataset.values() for row in rows}

    @mlflow.trace
    def predict(dataset, case_id, state, question):
        body = {"model": args.model, "state": state, "questions": {"answer": question}}
        if args.layout != "model-default":
            body["read_kwargs"] = {"decision_attention_layout": args.layout}
        start = time.perf_counter()
        try:
            request = urllib.request.Request(args.endpoint, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=120) as response:
                output = json.load(response)
            answer = output["answers"]["answer"]
            if answer["type"] != question["type"] or not answer["probabilities"]:
                raise ValueError("invalid decision response")
            values = list(answer["probabilities"].values())
            if not all(math.isfinite(x) and 0 <= x <= 1 for x in values) or abs(sum(values) - 1) > .01:
                raise ValueError("invalid decision probabilities")
        except urllib.error.HTTPError as exc:
            detail = exc.read(4096).decode("utf-8", errors="replace")
            output = {"error": f"HTTP {exc.code}: {detail}"}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            output = {"error": str(exc)}
        output["elapsed_ms"] = (time.perf_counter() - start) * 1000
        if args.export_jsonl:
            record = {"dataset": dataset, "case_id": case_id, "expected": expected[(dataset, case_id)],
                      "output": output}
            with write_lock, args.export_jsonl.open("a") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        return output

    # Fail promptly on an incompatible server or request shape instead of
    # spending the entire rental recording hundreds of identical errors.
    probe = rows_by_dataset[datasets[0]][0]["inputs"]
    probe_body = {"model": args.model, "state": probe["state"], "questions": {"answer": probe["question"]}}
    if args.layout != "model-default":
        probe_body["read_kwargs"] = {"decision_attention_layout": args.layout}
    probe_request = urllib.request.Request(args.endpoint, data=json.dumps(probe_body).encode(),
                                           headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(probe_request, timeout=120) as response:
        probe_answer = json.load(response)["answers"]["answer"]
    if probe_answer["type"] != probe["question"]["type"] or not probe_answer["probabilities"]:
        raise ValueError("The model server returned an invalid smoke-test response")

    with mlflow.start_run(run_name=args.run_label):
        mlflow.log_params({"model": args.model, "revision": args.revision, "image_digest": args.image_digest,
                           "gpu": args.gpu, "layout": args.layout, "endpoint": args.endpoint})
        for name in datasets:
            rows = rows_by_dataset[name]
            result = evaluate(data=rows, predict_fn=predict, scorers=[exact_agreement, decision_score])
            for metric, value in result.metrics.items():
                if isinstance(value, (int, float)) and math.isfinite(value):
                    mlflow.log_metric(name + "." + metric.replace("/", "."), value)
            print(json.dumps({"dataset": name, "count": len(rows), "metrics": result.metrics}, default=str), flush=True)


if __name__ == "__main__":
    main()
