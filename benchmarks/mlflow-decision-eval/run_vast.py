"""Run the fixed MLflow datasets on one Vast A100 under external budget limits."""
import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parents[1] / "nemotron-3.5-decision-8b"
sys.path.insert(0, str(BASE))
import run_vast_campaign as lease
import run_vast_onstart as transport

CONFIGS = ("nemotron", "tev", "d1", "mammoth")
REVISION = "5c68f465abcb82d1358a751c2016165018caba10"


def watchdog(run):
    (run / "budget-watchdog-ready").touch()
    plan = lease.metadata(run)
    model = "nemotron"
    model_started = plan["started"]
    while not (run / "cleanup.json").exists():
        now = time.time()
        if (run / "destroy-now").exists() or now >= plan["deadline"] or now - (run / "heartbeat").stat().st_mtime > 75:
            break
        if now - model_started >= plan["per_model_seconds"]:
            print(f"Stopping at per-model deadline: {model}", flush=True)
            break
        if (run / "id").exists():
            try:
                status = transport.logs(int((run / "id").read_text()), "BENCH_STATUS")
                starts = re.findall(r"BENCH_STATUS start (nemotron|tev|d1|mammoth)", status)
                if starts and starts[-1] != model:
                    model = starts[-1]
                    model_started = now
                    # The first model is charged for campaign bootstrap.
                    if model == "nemotron":
                        model_started = plan["started"]
                    lease.save(run / "budget-stage.json", {"model": model, "started": model_started})
                if model_started and now - model_started >= plan["per_model_seconds"]:
                    print(f"Stopping at per-model deadline: {model}", flush=True)
                    break
            except (RuntimeError, subprocess.TimeoutExpired, OSError):
                pass
        time.sleep(10)
    for _ in range(40):
        try:
            lease.destroy(run)
            return
        except (RuntimeError, subprocess.TimeoutExpired, OSError, KeyError) as exc:
            print(f"Cleanup retry: {exc}", flush=True)
            time.sleep(4)
    raise RuntimeError("Could not confirm cleanup")


def run_campaign(offers_path, offer_id, budget):
    offer = next(o for o in json.loads(offers_path.read_text()) if int(o["id"]) == offer_id)
    if (offer["gpu_name"] not in ("A100 PCIE", "A100 SXM4") or offer["num_gpus"] != 1
            or offer["gpu_ram"] < 78 * 1024 or offer["verification"] != "verified"
            or offer["disk_space"] < 180 or offer["cuda_max_good"] < 13.2):
        raise ValueError("Select one verified A100 80 GB with 180 GB disk")
    rate = Decimal(str(offer["dph_total"]))
    transfer = Decimal("120") * Decimal(str(offer["inet_down_cost"])) + Decimal(str(offer["inet_up_cost"]))
    credit = Decimal(str(lease.cli("show", "user")["credit"]))
    if budget <= 0 or budget > credit / 2:
        raise ValueError("Budget must be positive and at most half of current Vast credit")
    cap = budget
    # Hold $0.10 beyond the download reservation for rounding and billing delays.
    duration = min(4200, int((cap - transfer - Decimal("0.10")) / rate * 3600))
    per_model = int(Decimal("0.70") / rate * 3600)
    if duration < 1800 or rate > Decimal("1.60") or transfer > Decimal("0.50"):
        raise ValueError("Offer does not leave enough compute time within the budget")
    run = Path.cwd() / ("mlflow-live-" + secrets.token_hex(4))
    run.mkdir()
    now = time.time()
    plan = {"label": "mlflow-decision-" + run.name, "started": now, "deadline": now + duration,
            "offer_id": offer_id, "gpu_disk_usd_hour": float(rate), "campaign_cap_usd": float(cap),
            "per_model_cap_usd": 1.0, "per_model_seconds": per_model,
            "download_reserve_usd": float(transfer), "image": lease.IMAGE}
    lease.save(run / "rental-plan.json", plan)
    lease.tick(run)
    with (run / "watchdog.log").open("ab") as log:
        process = subprocess.Popen([sys.executable, __file__, "--watchdog", str(run)],
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    try:
        for _ in range(40):
            if (run / "budget-watchdog-ready").exists() and process.poll() is None:
                break
            time.sleep(.1)
        else:
            raise RuntimeError("External watchdog failed to start")
        command = ("curl -fsSL --retry 2 --max-time 60 "
                   f"https://raw.githubusercontent.com/barakplasma/tev-d1-vllm-docs/{REVISION}/"
                   "benchmarks/mlflow-decision-eval/vast_run.sh | "
                   f"bash -s -- {REVISION}")
        (run / "create-started").touch()
        result = lease.cli("create", "instance", offer_id, "--image", lease.IMAGE, "--label", plan["label"],
                           "--disk", 180, "--ssh", "--cancel-unavail", "--onstart-cmd", command, limit=38)
        lease.save(run / "rental.json", {k: result[k] for k in ("success", "new_contract", "msg", "status_code") if k in result})
        if not result.get("success") or not result.get("new_contract"):
            raise RuntimeError(f"Rental failed: {result.get('msg', 'unknown error')}")
        instance = int(result["new_contract"])
        (run / "id").write_text(str(instance))
        print(f"Started instance {instance}; run directory {run}", flush=True)
        transport.monitor(run, instance, CONFIGS)
    finally:
        (run / "destroy-now").touch()
        for _ in range(60):
            if (run / "cleanup.json").exists():
                break
            time.sleep(1)
        print(f"Run directory: {run}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watchdog", type=Path)
    parser.add_argument("--offers", type=Path)
    parser.add_argument("--offer-id", type=int)
    parser.add_argument("--budget", type=Decimal, help="Remaining total USD budget, including transfers")
    args = parser.parse_args()
    if args.watchdog:
        watchdog(args.watchdog)
    elif args.offers and args.offer_id and args.budget is not None:
        def interrupted(number, _):
            raise KeyboardInterrupt(f"Signal {signal.Signals(number).name}")
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGHUP, interrupted)
        run_campaign(args.offers, args.offer_id, args.budget)
    else:
        parser.error("Supply --offers, --offer-id and --budget")
