"""Import verified Vast request records into SQLite and create MLflow evaluation runs."""
import argparse
import json
import math
import os
from pathlib import Path
import sqlite3
import tarfile

import mlflow
from mlflow.genai import evaluate
from evaluate import load_rows, exact_agreement, decision_score

ROOT = Path(__file__).resolve().parent
MODELS = {
    'nemotron': ('nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16', '23d5cfcfa6df559b92b1d4be81c7d980055f829e'),
    'tev': ('togethercomputer/Tev1-4B-experimental', '0b7becf017daa0e5eb222f8ce7483c8c8259c52f'),
    'd1': ('LiquidAI/d1-3B', '051bcc464b01b9f92942b364d9586b0ef5912432'),
    'mammoth': ('baselabs/mammoth-1', '858aab610d4d124315ebf72d2f36c5e7341f758f'),
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--model-key', choices=MODELS, required=True)
    parser.add_argument('--database', type=Path, default=ROOT / 'evaluation.sqlite')
    args = parser.parse_args()
    with tarfile.open(args.archive, 'r:gz') as archive:
        member = archive.getmember(args.model_key + '/requests.jsonl')
        records = [json.loads(line) for line in archive.extractfile(member)]
    datasets = {name: list(load_rows(name)) for name in ('when2call', 'evalsafe')}
    fixtures = {(r['inputs']['dataset'], r['inputs']['case_id']): r for rows in datasets.values() for r in rows}
    observations = {}
    for item in records:
        key = (item['dataset'], item['case_id'])
        if key in observations or key not in fixtures or item['expected'] != fixtures[key]['expectations']:
            raise ValueError(f'Duplicate, unknown, or mismatched record {key}')
        observations[key] = item['output']
    with sqlite3.connect(args.database) as db:
        db.execute('''CREATE TABLE IF NOT EXISTS benchmark_observations (
          model_key TEXT NOT NULL, dataset TEXT NOT NULL, case_id TEXT NOT NULL,
          expected_json TEXT NOT NULL, output_json TEXT NOT NULL,
          PRIMARY KEY(model_key, dataset, case_id))''')
        for key, output in observations.items():
            db.execute('INSERT OR REPLACE INTO benchmark_observations VALUES (?, ?, ?, ?, ?)',
                       (args.model_key, *key, json.dumps(fixtures[key]['expectations']), json.dumps(output)))
    os.environ['MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION'] = 'true'
    os.environ['MLFLOW_ENABLE_ASYNC_LOGGING'] = 'false'
    mlflow.set_tracking_uri('sqlite:///' + str(args.database.resolve()))
    mlflow.set_experiment('decision-benchmark')
    model, revision = MODELS[args.model_key]
    for dataset, rows in datasets.items():
        selected = [r for r in rows if (dataset, r['inputs']['case_id']) in observations]
        if not selected:
            continue
        @mlflow.trace
        def replay(dataset, case_id, state, question):
            return observations[(dataset, case_id)]
        with mlflow.start_run(run_name=f'{args.model_key}-{dataset}-vast-import'):
            mlflow.log_params({'model': model, 'revision': revision, 'dataset': dataset,
                               'gpu': 'NVIDIA A100 80GB', 'source': 'Vast.ai recorded responses',
                               'image_digest': 'sha256:63551efc48aedc623bfc6e9fbb99a5d6a4db385aed8e50b10a5f425b5af51979',
                               'layout': 'state_sees_own_question' if args.model_key == 'nemotron' else 'model-default',
                               'logprobs_mode': 'raw_logprobs' if args.model_key in ('tev', 'd1') else 'default',
                               'trace_origin': 'local replay of saved outputs; latency is in elapsed_ms',
                               'case_count': len(selected)})
            result = evaluate(data=selected, predict_fn=replay, scorers=[exact_agreement, decision_score])
            errors = sum(bool(observations[(dataset, r['inputs']['case_id'])].get('error')) for r in selected)
            mlflow.log_metric('request_errors', errors)
            for metric, value in result.metrics.items():
                if isinstance(value, (int, float)) and math.isfinite(value):
                    mlflow.log_metric(metric.replace('/', '.'), value)
            print(json.dumps({'model': args.model_key, 'dataset': dataset, 'count': len(selected),
                              'errors': errors, 'metrics': result.metrics}), flush=True)
    mlflow.flush_trace_async_logging()

if __name__ == '__main__':
    main()
