"""Replay the October suite on NVIDIA's hosted decision API (Python 3)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request
import zipfile

MODEL = "nvidia/nemotron-3.5-decision-8b"
URL = "https://integrate.api.nvidia.com/v1/systemone"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
parser.add_argument("directory", type=Path, help="new output directory")
parser.add_argument("--prepare-only", action="store_true")
a = parser.parse_args()
if hashlib.file_digest(a.archive.open("rb"), "sha256").hexdigest() != "771dac3410a25b6e612c5bb910114ef4d2d079cbf9de91d2acda79fc39046276":
    sys.exit("Unexpected archive SHA-256")
a.directory.mkdir(parents=True, exist_ok=False)
with zipfile.ZipFile(a.archive) as z:
    for name in ("fixture.json", "mailbox.json", "benchmark.py"):
        (a.directory / name).write_bytes(z.read("payload/" + name))
# The endpoint accepts text/JSON. Preserve source files; filter the four
# image fixtures in a working copy and leave every text task unchanged.
fixture = a.directory / "fixture.json"
original = fixture.rename(a.directory / "fixture-original.json")
doc = json.loads(original.read_bytes())
doc["tasks"] = [t for t in doc["tasks"] if "image" not in t]
fixture.write_text(json.dumps(doc, ensure_ascii=False))
script = a.directory / "benchmark.py"
src = script.read_text()
def edit(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new)
edit(" return b\n", " b.pop('chat_template_kwargs',None)\n return b\n")
edit("os.environ.get('DECISION_URL','http://127.0.0.1:8001/v1/systemone')", repr(URL))
edit("ensure_ascii=False).encode(),headers={'Content-Type':'application/json'}", "ensure_ascii=False).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+os.environ['NVIDIA_API_KEY']}")
edit("for length in ([] if args.name=='jev' else ['short','medium','long']):", "for length in []:  # no streaming generation")
script = a.directory / "replay_generated.py"
script.write_text(src)
compile(src, str(script), "exec")
assert len(doc["tasks"]) + len(json.loads((a.directory/"mailbox.json").read_bytes())["tasks"]) == 376
if a.prepare_only:
    print("Prepared 752 text quality requests"); sys.exit(0)
key = os.getenv("NVIDIA_API_KEY")
if not key:
    sys.exit("Set NVIDIA_API_KEY in the process environment.")
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None
urllib.request.install_opener(urllib.request.build_opener(NoRedirect()))
body = {"model": MODEL, "state": "The report was released Tuesday.", "questions": {"released": {"type": "noul", "instructions": "Was the report released?"}}}
req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type":"application/json","Authorization":"Bearer "+key})
with urllib.request.urlopen(req, timeout=30) as resp:
    result = json.load(resp)
assert "noul" in result["answers"]["released"], "Unexpected response; stopped before batch"
import runpy
sys.argv = [str(script), "--model", MODEL, "--name", "nemotron", "--cache", "provider-unknown", "--quality"]
runpy.run_path(str(script), run_name="__main__")
