"""Run a Vast benchmark when the controller cannot reach an SSH port."""
import argparse
import base64
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import re
import secrets
import shlex
import signal
import subprocess
import sys
import tarfile
import time

import run_vast_campaign as lease

CONFIGS = ("nemotron-accuracy", "nemotron-throughput")
FILES = ("vast_onstart.sh", "run_same_gpu.sh", "replay_vllm.py")
STARTUP_TIMEOUT = 600
CONFIG_TIMEOUT = 2100


def startup_command(configs=CONFIGS):
    with io.BytesIO() as buffer:
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            for name in FILES:
                archive.add(Path(__file__).resolve().with_name(name), arcname=name)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    command = (
        "mkdir -p /workspace/decision-benchmark && cd /workspace/decision-benchmark && "
        f"printf '%s' {shlex.quote(encoded)} | base64 -d | tar -xz && "
        f"bash vast_onstart.sh {shlex.join((lease.IMAGE, *configs))}"
    )
    if len(command.encode()) > 16 * 1024:
        raise ValueError("Compressed bootstrap exceeds Vast's 16 KB startup-script limit")
    return command


def logs(instance, filter_text):
    args = ["vastai", "logs", str(instance), "--tail", "8000", "--filter", filter_text, "--retry", "1", "--raw"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=25)
    if result.returncode:
        raise RuntimeError(f"Vast log collection exited with status {result.returncode}")
    return result.stdout


def parse_parts(text, config):
    expression = rf"^BENCH_DATA {re.escape(config)} (\d{{6}}) ([a-f0-9]{{64}}) ([a-f0-9]+)$"
    parts = {}
    for index, checksum, encoded in re.findall(expression, text, re.MULTILINE):
        try:
            content = bytes.fromhex(encoded)
        except ValueError:
            continue
        if hashlib.sha256(content).hexdigest() == checksum:
            parts[int(index)] = content
    return parts


def download(run, instance, config, count, expected_digest):
    initial = logs(instance, f"BENCH_DATA {config}")
    (run / f"log-export-{config}.txt").write_text(initial)
    parts = parse_parts(initial, config)
    for offset in range(0, count, 10):
        lease.tick(run)
        if any(index not in parts for index in range(offset, min(offset + 10, count))):
            block = logs(instance, f"BENCH_DATA {config} {offset:06d}"[:-1])
            with (run / f"log-export-{config}.txt").open("a") as file:
                file.write(block)
            parts.update(parse_parts(block, config))
    try:
        payload = b"".join(parts[index] for index in range(count))
    except (KeyError, ValueError) as error:
        raise RuntimeError(f"Incomplete archive in Vast logs for {config}") from error
    if hashlib.sha256(payload).hexdigest() != expected_digest:
        raise RuntimeError(f"Archive checksum mismatch for {config}")
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        for member in archive.getmembers():
            path = Path(member.name)
            if member.name not in ("runtime.txt", "hardware.txt") and (path.is_absolute() or path.parts[0] != config or ".." in path.parts):
                raise ValueError(f"Unexpected archive member {member.name!r}")
            if not member.isfile():
                raise ValueError(f"Expected files only in benchmark archive: {member.name}")
    (run / f"results-{config}.tar.gz").write_bytes(payload)


def monitor(run, instance, configs):
    started = time.monotonic()
    last_progress = started
    seen_status = set()
    completed = set()
    failed = {}
    while True:
        lease.tick(run)
        try:
            status_text = logs(instance, "BENCH_STATUS") + logs(instance, "BENCH_MANIFEST")
        except (RuntimeError, subprocess.TimeoutExpired):
            status_text = ""
        markers = {line for line in status_text.splitlines()
                   if line.startswith(("BENCH_STATUS ", "BENCH_MANIFEST "))}
        new_markers = markers - seen_status
        if new_markers:
            seen_status.update(new_markers)
            last_progress = time.monotonic()
            (run / "provider-progress.log").write_text("\n".join(sorted(seen_status)) + "\n")
            for line in sorted(new_markers):
                if line.startswith("BENCH_STATUS "):
                    print(f"Vast startup job: {line.removeprefix('BENCH_STATUS ')}", flush=True)
        if any(line.startswith("BENCH_STATUS fatal ") for line in seen_status):
            raise RuntimeError("Vast startup script reported a fatal error; check provider logs")
        for config, code, count, digest in re.findall(
            r"BENCH_MANIFEST ([\w-]+) (\d+) (\d+) ([a-f0-9]{64})", "\n".join(sorted(seen_status))
        ):
            if config in configs and config not in completed:
                if int(code):
                    diagnostics = logs(instance, f"BENCH_DIAGNOSTIC {config}")
                    (run / f"diagnostic-{config}.log").write_text(diagnostics)
                try:
                    download(run, instance, config, int(count), digest)
                except RuntimeError:
                    if not int(code):
                        raise
                    print(f"Preserved {config} diagnostics; its log archive could not be verified.", flush=True)
                else:
                    print(f"Collected and verified {config} from Vast logs (exit {code}).", flush=True)
                completed.add(config)
                if int(code):
                    failed[config] = int(code)
        if len(completed) == len(configs):
            if failed:
                raise RuntimeError(f"Some configurations exited with errors: {failed}")
            return
        response = lease.cli("show", "instance", instance)
        info = response.get("instances") or response
        fields = ("id", "gpu_name", "num_gpus", "machine_id", "actual_status", "intended_status",
                  "dph_total", "start_date", "cuda_max_good", "status_msg")
        lease.save(run / "instance.json", {key: info.get(key) for key in fields})
        if info.get("actual_status") in ("exited", "unknown", "offline"):
            raise RuntimeError(f"Vast reported {info['actual_status']} before all artifacts arrived")
        waiting = time.monotonic() - last_progress
        if waiting > (CONFIG_TIMEOUT if any(x.startswith("BENCH_STATUS start ") for x in seen_status) else STARTUP_TIMEOUT):
            raise TimeoutError("Provider logs stopped reporting benchmark progress")
        time.sleep(12)


def run_campaign(offers_file, offer_id, allowance, a100, include_controls=False):
    offers = json.loads(offers_file.read_text())
    offer = next(row for row in offers if int(row["id"]) == offer_id)
    disk = 150 if a100 else 100
    model_names = ("A100 PCIE", "A100 SXM4") if a100 else ("L40S",)
    configs = (*CONFIGS, "mammoth") if a100 else CONFIGS
    if include_controls:
        configs += ("tev", "d1")
    if (offer["gpu_name"] not in model_names or offer["num_gpus"] != 1 or offer["verification"] != "verified"
            or offer["disk_space"] < disk or offer["cuda_max_good"] < 13.2
            or (a100 and offer["gpu_ram"] < 78 * 1024)):
        raise ValueError(f"Select one verified {', '.join(model_names)} with {disk} GB disk and CUDA 13.2 support")
    if a100 and allowance > Decimal(str(lease.cli("show", "user")["credit"])) / 2:
        raise ValueError("The A100 allowance exceeds half of the current Vast.ai credit")
    rate = Decimal(str(offer["dph_total"]))
    download_gb = 120 if include_controls else 100 if a100 else 50
    transfer = download_gb * Decimal(str(offer["inet_down_cost"])) + Decimal(str(offer["inet_up_cost"]))
    limit = min(4200, int((allowance - transfer - Decimal("0.20")) / rate * 3600))
    if limit < 1800 or rate > Decimal("1.60" if a100 else "0.80"):
        raise ValueError("Selected offer would not leave enough time within the spending allowance")
    script = startup_command(configs)
    run = Path.cwd() / ("logs-live-" + secrets.token_hex(4))
    run.mkdir()
    now = time.time()
    plan = dict(label=f"decision-benchmark-{run.name}", offer_id=offer_id, gpu_disk_usd_hour=float(rate),
                transfer_reserve_usd=float(transfer), available_usd=float(allowance), deadline=now + limit,
                started=now, image=lease.IMAGE, configurations=configs, disk_gb=disk,
                control_channel="Vast startup command and HTTPS log retrieval")
    lease.save(run / "rental-plan.json", plan)
    lease.tick(run)
    with (run / "watchdog.log").open("ab") as log:
        guard = subprocess.Popen([sys.executable, lease.__file__, "--watchdog", str(run)],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    try:
        for _ in range(40):
            if (run / "watchdog-ready").exists() and guard.poll() is None:
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("External cleanup watchdog failed to start")
        (run / "create-started").touch()
        result = lease.cli("create", "instance", offer_id, "--image", lease.IMAGE, "--label", plan["label"],
                           "--disk", disk, "--ssh", "--cancel-unavail", "--onstart-cmd", script, limit=38)
        safe_result = {key: result[key] for key in ("new_contract", "success", "status_code", "msg") if key in result}
        lease.save(run / "rental.json", safe_result)
        if not result.get("success") or not result.get("new_contract"):
            raise RuntimeError(f"Vast rejected the startup-job rental: {safe_result}")
        instance = int(result["new_contract"])
        (run / "id").write_text(str(instance))
        print(f"Instance {instance} created with provider-log control. Campaign files: {run}", flush=True)
        monitor(run, instance, configs)
    finally:
        if (run / "watchdog-ready").exists():
            (run / "destroy-now").touch()
            for _ in range(55):
                if (run / "cleanup.json").exists():
                    break
                time.sleep(1)
            else:
                print("Cleanup remains pending in the external watchdog.", flush=True)
        print(f"Campaign files: {run}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("offers", type=Path)
    parser.add_argument("offer_id", type=int)
    parser.add_argument("--allowance", required=True, type=Decimal)
    parser.add_argument("--a100", action="store_true", help="Add Mammoth on one 80 GB A100")
    parser.add_argument("--include-controls", action="store_true", help="Also replay the pinned Tev and d1 on the A100")
    args = parser.parse_args()
    if args.allowance <= 0 or (not args.a100 and args.allowance > 3):
        parser.error("Use a positive allowance, within the $3 cap for the original L40S campaign.")
    if args.include_controls and not args.a100:
        parser.error("--include-controls requires --a100.")
    def interrupted(number, _):
        raise KeyboardInterrupt(f"Signal {signal.Signals(number).name}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    run_campaign(args.offers, args.offer_id, args.allowance, args.a100, args.include_controls)
