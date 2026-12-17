import collections, hashlib, json, random
from pathlib import Path
import pyarrow.parquet as pq

here = Path(__file__).resolve().parent
randomizer = random.Random(20261217)
when = [json.loads(line) for line in (here / 'when2call.jsonl').open()]
groups = collections.defaultdict(list)
for row in when:
    groups[row['correct_answer']].append(row)
# Include every published answer category, with equal representation.
selected = []
for name, rows in sorted(groups.items()):
    randomizer.shuffle(rows)
    selected.extend(rows[:100])
questions = pq.read_table(here / 'questions.parquet').to_pylist()
groups = collections.defaultdict(list)
for row in questions:
    if (row['openai']['status'] == 'ok' and row['anthropic']['status'] == 'ok'
            and row['openai']['answer_json'] == row['anthropic']['answer_json']):
        groups[row['kind']].append(row)
eval_rows = []
for kind, rows in sorted(groups.items()):
    randomizer.shuffle(rows)
    # Spread across documents to avoid repeated cases dominating.
    used = set()
    for row in rows:
        if row['case_id'] in used:
            continue
        used.add(row['case_id'])
        eval_rows.append(row)
        if len(used) == 100:
            break
manifest = {'seed': 20261217, 'when2call': {'revision':'0582f7749df63a96fdc3070932e83e72396ace53',
            'count':len(selected), 'classes':dict(collections.Counter(r['correct_answer'] for r in selected))},
            'evalsafe': {'revision':'bda14bdd85be4d93140a842332359f526543b314',
            'count':len(eval_rows), 'classes':dict(collections.Counter(r['kind'] for r in eval_rows)),
            'reference':'model-generated consensus, selected where the two source answers agree'}}
for name, rows in [('when2call-subset',selected),('evalsafe-subset',eval_rows)]:
    target=here/(name+'.jsonl')
    target.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
    manifest[name+'-sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
(here/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
