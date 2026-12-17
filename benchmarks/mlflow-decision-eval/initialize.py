"""Initialize SQL tracking, benchmark datasets and historical measurement data."""
import csv
import json
from pathlib import Path
import sqlite3

import mlflow
from mlflow.genai.datasets import create_dataset, search_datasets

import evaluate as benchmark

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
DATABASE = ROOT / "evaluation.sqlite"

mlflow.set_tracking_uri("sqlite:///" + str(DATABASE))
experiment = mlflow.set_experiment("decision-benchmark")
manifest = json.loads((ROOT / "manifest.json").read_text())
existing = {dataset.name: dataset for dataset in search_datasets(experiment_ids=[experiment.experiment_id])}
for name in benchmark.DATASETS:
    dataset_name = name + "-seed-20261217"
    if dataset_name not in existing:
        dataset = create_dataset(name=dataset_name, experiment_id=experiment.experiment_id,
                                 tags={"source_revision": manifest[name]["revision"],
                                       "selection": "balanced fixed-seed subset"})
        dataset.merge_records(list(benchmark.load_rows(name)))

with sqlite3.connect(DATABASE) as db:
    db.execute("""CREATE TABLE IF NOT EXISTS benchmark_historical (
       source TEXT NOT NULL, row_number INTEGER NOT NULL, record_json TEXT NOT NULL,
       PRIMARY KEY (source, row_number))""")
    for source in (
        "benchmarks/nemotron-3.5-decision-8b/results-vast-a100-20261217/unified.csv",
        "benchmarks/nemotron-3.5-decision-8b/results-vast-a100-20261217/serving.csv",
        "benchmarks/nemotron-3.5-decision-8b/results-vast-20261217/unified.csv",
        "benchmarks/nemotron-3.5-decision-8b/results-20261216/unified.csv",
    ):
        with (REPO / source).open() as file:
            for index, row in enumerate(csv.DictReader(file)):
                db.execute("INSERT OR REPLACE INTO benchmark_historical VALUES (?, ?, ?)",
                           (source, index, json.dumps(row, ensure_ascii=False)))
    db.commit()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
print("Initialized", DATABASE)
