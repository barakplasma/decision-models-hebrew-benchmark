"""Replay the frozen October decision benchmark against local vLLM only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
import urllib.request
import zipfile

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
ARCHIVE_SHA = "771dac3410a25b6e612c5bb910114ef4d2d079cbf9de91d2acda79fc39046276"
LAYOUTS = ("state_sees_own_question", "state_sees_no_questions")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
parser.add_argument("directory", type=Path, help="fresh output directory")
parser.add_argument("--port", type=int, default=8001)
parser.add_argument("--model", default=MODEL, help="local served model ID")
parser.add_argument("--layout", choices=LAYOUTS, default=LAYOUTS[0])
parser.add_argument("--prepare-only", action="store_true")
parser.add_argument("--quality-only", action="store_true", help="skip load and compound search after quality; prefilter still runs")
parser.add_argument("--revision", default=None, help="record actual model revision")
parser.add_argument("--image-digest", default=None, help="record actual serving image digest")
a = parser.parse_args()
if not 1 <= a.port <= 65535:
    parser.error("invalid port")
with a.archive.open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_SHA:
        sys.exit("Unexpected archive SHA-256")
a.directory.mkdir(parents=True, exist_ok=False)
with zipfile.ZipFile(a.archive) as z:
    for name in ("fixture.json", "mailbox.json", "benchmark.py"):
        (a.directory / name).write_bytes(z.read("payload/" + name))
fixture = a.directory / "fixture.json"
original = fixture.rename(a.directory / "fixture-original.json")
doc = json.loads(original.read_bytes())
image_count = sum("image" in t for t in doc["tasks"])
doc["tasks"] = [t for t in doc["tasks"] if "image" not in t]
fixture.write_text(json.dumps(doc, ensure_ascii=False))
if image_count != 4 or len(doc["tasks"]) + len(json.loads((a.directory / "mailbox.json").read_bytes())["tasks"]) != 376:
    sys.exit("Unexpected fixture counts")

src = (a.directory / "benchmark.py").read_text()
def edit(old, new):
    global src
    if src.count(old) != 1:
        raise ValueError("Original runner changed: " + old)
    src = src.replace(old, new)

# Preserve all original evidence, instructions, criteria, labels and order.
# Chat-only options and unsupported images are the only exclusions.
edit(" return b\n", " b.pop('chat_template_kwargs',None)\n b['read_kwargs']={'decision_attention_layout':"+repr(a.layout)+"}\n return b\n")
edit("for length in ([] if args.name=='jev' else ['short','medium','long']):", "for length in []:  # Nemotron decision model has no chat decoder")
# Prevent partial multi-question responses from inflating decisions/s.
edit("  r['response']=o;r['usage']=o.get('usage',{});r['status']=200\n",
     "  r['response']=o;r['usage']=o.get('usage',{})\n"
     "  if set(o['answers'])!=set(b['questions']):raise ValueError('Missing or extra answer IDs')\n"
     "  for k,answer in o['answers'].items():\n"
     "   if answer.get('type')!=b['questions'][k]['type'] or not isinstance(answer.get('probabilities'),dict) or not answer['probabilities']:raise ValueError('Invalid answer type or distribution')\n"
     "   if any(not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1 for v in answer['probabilities'].values()):raise ValueError('Invalid probability')\n"
     "   if abs(sum(answer['probabilities'].values())-1)>0.01:raise ValueError('Unnormalized probabilities')\n"
     "   q=b['questions'][k];kind=q['type']\n"
     "   if kind=='noul' and (not isinstance(answer.get('noul'),(int,float)) or not 0<=answer['noul']<=1):raise ValueError('Invalid NOUL')\n"
     "   if kind=='choice' and answer.get('choice') not in q['criteria']:raise ValueError('Unknown choice')\n"
     "   if kind=='score' and (not isinstance(answer.get('score'),(int,float)) or not 0<=answer['score']<=len(q['criteria'])-1 or set(answer['probabilities'])!={str(i) for i in range(len(q['criteria']))}):raise ValueError('Invalid score or level labels')\n"
     "  r['status']=200\n")
if a.quality_only:
    edit("# Identical logical state prefix across questions:", "(OUT/'summary.json').write_text(json.dumps(summary,indent=2));raise SystemExit(0)\n# Identical logical state prefix across questions:")
script = a.directory / "replay_vllm_generated.py"
script.write_text(src)
compile(src, str(script), "exec")
url = f"http://127.0.0.1:{a.port}/v1/systemone"
(a.directory / "provenance.json").write_text(json.dumps({
    "archive_sha256": ARCHIVE_SHA, "model": a.model, "revision": a.revision,
    "image_digest": a.image_digest, "runtime": "local vLLM",
    "layout": a.layout, "endpoint": url, "quality_requests": 752,
    "unsupported_image_requests": 8, "quality_only": a.quality_only,
    "cache_label": "off (operator must disable prefix caching)"
}, indent=2))
if a.prepare_only:
    print("Prepared 752 text quality requests; 8 image requests excluded.")
    sys.exit(0)

# No redirects, proxies or public endpoint fallbacks. Local inference only.
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()))
os.environ["DECISION_URL"] = url

def smoke(questions, instructions=None):
    body = {"model": a.model, "state": "The client confirmed release on Tuesday.",
            "questions": questions, "read_kwargs": {"decision_attention_layout": a.layout}}
    if instructions is not None:
        body["instructions"] = instructions
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as response:
        result = json.load(response)
    answers = result["answers"]
    if set(answers) != set(questions):
        raise ValueError("Smoke test: answer IDs differ")
    for k, q in questions.items():
        answer = answers[k]
        ps = answer["probabilities"]
        if (answer.get("type") != q["type"] or not ps or
            any(not math.isfinite(p) or not 0 <= p <= 1 for p in ps.values()) or
            abs(sum(ps.values()) - 1) > .01):
            raise ValueError("Smoke test: invalid distribution")
        if q["type"] == "noul" and not 0 <= answer["noul"] <= 1:
            raise ValueError("Smoke test: invalid NOUL")
        if q["type"] == "choice" and answer["choice"] not in q["criteria"]:
            raise ValueError("Smoke test: invalid choice")
        if q["type"] == "score" and (not 0 <= answer["score"] <= len(q["criteria"])-1 or
                                     set(ps) != {str(i) for i in range(len(q["criteria"]))}):
            raise ValueError("Smoke test: incompatible score labels")
    return result

# Both the baseline null descriptions and improved instructions must work.
smoke({"choice": {"type": "choice", "instructions": "Select status",
                  "criteria": {"released": None, "pending": None}}})
smoke({
    "noul": {"type": "noul", "instructions": "Was the release confirmed?",
             "criteria": {"true": "Explicit confirmation", "false": "No confirmation"}},
    "choice": {"type": "choice", "instructions": "Select status",
               "criteria": {"released": "Confirmed release", "pending": "Not confirmed"}},
    "score": {"type": "score", "instructions": "How direct is the evidence?",
              "criteria": ["None", "Indirect", "Direct"]}
}, "Use only explicit evidence in the state.")
print("Local decision smoke tests passed; beginning original workloads.", flush=True)
sys.argv = [str(script), "--model", a.model, "--name", "nemotron",
            "--cache", "off", "--quality"]
runpy.run_path(str(script), run_name="__main__")
