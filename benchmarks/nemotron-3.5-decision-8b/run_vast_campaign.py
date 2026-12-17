"""Rent one Vast instance with an independent local cleanup process."""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import time
from decimal import Decimal
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
HERE = Path.cwd()
IMAGE = 'vllm/vllm-openai@sha256:63551efc48aedc623bfc6e9fbb99a5d6a4db385aed8e50b10a5f425b5af51979'
os.umask(0o077)


def cli(*args, limit=20):
    result = subprocess.run(['vastai', *map(str, args), '--retry', '1', '--raw'],
                            capture_output=True, text=True, timeout=limit)
    for stream in (result.stdout, result.stderr):
        try:
            return json.loads(stream)
        except ValueError:
            pass
    excerpt = result.stdout.strip()
    if args[0] == 'ssh-url' and excerpt.startswith('ssh://') and result.returncode == 0:
        return excerpt
    if args[:2] in (('create', 'ssh-key'), ('delete', 'ssh-key')) and result.returncode == 0:
        return {}  # Confirm mutations against the key list.
    raise RuntimeError(f"Vast command {args[:2]} failed (exit {result.returncode}); no JSON response")


def save(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def metadata(run):
    return json.loads((run / 'rental-plan.json').read_text())


def discover(run):
    result = cli('show', 'instances-v1', '--label', metadata(run)['label'], '--limit', 25)
    return [int(row['id']) for row in result['instances'] if row['label'] == metadata(run)['label']]


def destroy(run):
    if (run / 'create-started').exists() and not (run / 'id').exists():
        # Let a possibly accepted request appear in the account before confirming absence.
        time.sleep(max(0, 45 - (time.time() - (run / 'create-started').stat().st_mtime)))
    found = set(discover(run))
    if (run / 'id').exists():
        instance = int((run / 'id').read_text())
        result = cli('show', 'instance', instance)
        if result.get('instances') or result.get('id'):
            found.add(instance)
        elif result.get('status_code') not in (None, 404):
            raise RuntimeError('Could not determine whether the instance exists')
    confirmations = []
    for instance in sorted(found):
        answer = cli('destroy', 'instance', instance, '-y')
        confirmations.append({'id': instance, 'response': answer})
    if discover(run):
        raise RuntimeError('The rental label still appears in Vast after destruction')
    if (run / 'id').exists():
        instance = int((run / 'id').read_text())
        result = cli('show', 'instance', instance)
        if result.get('status_code') != 404 and (result.get('instances') or result.get('id')):
            raise RuntimeError(f'Vast still lists instance {instance}')
        if result.get('status_code') not in (404, None) or (result.get('error') and result.get('status_code') != 404):
            raise RuntimeError('Could not independently verify instance deletion')
    save(run / 'cleanup.json', {'confirmed_absent': True, 'destroy_requests': confirmations, 'time': time.time()})
    print('Vast confirms the campaign rental is absent.', flush=True)


def watchdog(run):
    (run / 'watchdog-ready').touch()
    plan = metadata(run)
    while not (run / 'cleanup.json').exists():
        expired = time.time() >= plan['deadline']
        stale = time.time() - (run / 'heartbeat').stat().st_mtime > 70
        if expired or stale or (run / 'destroy-now').exists():
            reason = 'budget deadline' if expired else 'controller heartbeat expired' if stale else 'controller requested cleanup'
            print(f'Watchdog cleanup: {reason}', flush=True)
            try:
                destroy(run)
            except (RuntimeError, subprocess.TimeoutExpired, KeyError, OSError) as error:
                print(f'Retrying cleanup: {error}', flush=True)
                time.sleep(4)
        else:
            time.sleep(2)


def tick(run):
    (run / 'heartbeat').touch()
    if time.time() >= metadata(run)['deadline'] or (run / 'cleanup.json').exists():
        raise TimeoutError('Campaign deadline or watchdog cleanup reached')


def run_command(run, command, limit, name, check=True):
    start = time.monotonic()
    with (run / f'{name}.log').open('wb') as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as child:
            try:
                while child.poll() is None:
                    tick(run)
                    if time.monotonic() - start > limit:
                        raise TimeoutError(f'{name} exceeded {limit}s')
                    time.sleep(1)
            finally:
                if child.poll() is None:
                    child.kill()
            if check and child.returncode:
                raise RuntimeError(f'{name} exited with code {child.returncode}')
            return child.returncode


def export_results(run, ssh, selected):
    remote = ('cd /workspace/decision-benchmark/results && '
              'tar --exclude=fixture.json --exclude=fixture-original.json --exclude=mailbox.json '
              '--exclude=benchmark.py --exclude=replay_vllm_generated.py '
              '--exclude=quality.json -czf - -- runtime.txt ' + ' '.join(map(shlex.quote, selected)))
    destination = run / ('results-' + selected[-1] + '.tar.gz')
    for attempt in range(2):
        tick(run)
        temporary = destination.with_suffix('.tmp')
        with temporary.open('wb') as output, (run / 'export.log').open('ab') as log:
            try:
                response = subprocess.run([*ssh, remote], stdout=output, stderr=log, timeout=24)
            except subprocess.TimeoutExpired:
                continue
        if response.returncode == 0:
            temporary.replace(destination)
            return
    raise RuntimeError('Could not retrieve the selected result directories over SSH')


def controller(offers_file, offer_id, registered_key, allowance, proxy_ssh):
    offers = json.loads(offers_file.read_text())
    offer = next(row for row in offers if int(row['id']) == offer_id)
    if (offer['gpu_name'] != 'L40S' or offer['num_gpus'] != 1 or offer['verification'] != 'verified'
            or offer['disk_space'] < 100 or offer['cuda_max_good'] < 13.2):
        raise ValueError('Select a verified single L40S with 100 GB of disk and CUDA 13.2 support')
    rate = Decimal(str(offer['dph_total']))
    inbound = Decimal(str(offer['inet_down_cost']))
    outbound = Decimal(str(offer['inet_up_cost']))
    # 50 GB covers the image, all weights, tokenizer files and download overhead.
    # One outbound GB is far larger than the expected result bundle.
    transfer = 50 * inbound + outbound
    # Leave room for invoice lag and spending not yet posted under the reserve.
    stage_limit = min(4500, int((allowance - transfer - Decimal('0.20')) / rate * 3600))
    if stage_limit < 1800 or rate > Decimal('0.80'):
        raise ValueError('Selected offer would not leave enough time within the spending allowance')
    run = HERE / ('live-' + secrets.token_hex(4))
    run.mkdir()
    key = run / 'ssh-key'
    key_id = None
    selected = []
    print(f'Campaign directory: {run}', flush=True)
    if registered_key:
        shutil.copyfile(registered_key, key)
        key.chmod(0o600)
        shutil.copyfile(registered_key.with_suffix('.pub'), key.with_suffix('.pub'))
        registered = {}
    else:
        subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-C', run.name, '-f', str(key)], check=True)
        registered = cli('create', 'ssh-key', key.with_suffix('.pub').read_text().strip())
    pub = key.with_suffix('.pub').read_text().strip()
    keys = cli('show', 'ssh-keys')
    key_id = next((int(k['id']) for k in keys if (k.get('public_key') or '').split()[:2] == pub.split()[:2]), None)
    if key_id is None:
        raise RuntimeError(f"SSH key registration failed ({registered.get('status_code', 'unknown')})")
    try:
        save(run / 'rental-plan.json', {'label': 'decision-benchmark-' + run.name,
                                     'offer_id': offer_id, 'gpu_disk_usd_hour': float(rate),
                                     'transfer_reserve_usd': float(transfer), 'available_usd': float(allowance),
                                     'deadline': time.time() + stage_limit, 'image': IMAGE,
                                     'started': time.time()})
        tick(run)
        with (run / 'watchdog.log').open('ab') as log:
            guard = subprocess.Popen([sys.executable, __file__, '--watchdog', str(run)], stdout=log, stderr=log,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        for _ in range(40):
            if (run / 'watchdog-ready').exists() and guard.poll() is None:
                break
            time.sleep(0.1)
        else:
            raise RuntimeError('External cleanup watchdog failed to start')
        plan = metadata(run)
        (run / 'create-started').touch()
        # A single attempt avoids a duplicate lease if the create request times out.
        ssh_mode = ['--ssh'] if proxy_ssh else ['--ssh', '--direct']
        rented = cli('create', 'instance', offer_id, '--image', IMAGE, '--label', plan['label'],
                     '--disk', 100, *ssh_mode, '--cancel-unavail',
                     '--onstart-cmd', 'mkdir -p /workspace/decision-benchmark', limit=38)
        filtered = {k:rented[k] for k in ('new_contract','success','status_code','msg','error') if k in rented}
        save(run / 'rental.json', filtered)
        if not rented.get('success') or not rented.get('new_contract'):
            raise RuntimeError(f'Vast rejected the rental: {filtered}')
        instance = int(rented['new_contract'])
        (run / 'id').write_text(str(instance))
        print(f'Instance {instance} created, deadline in {stage_limit}s.', flush=True)
        provisioned = time.monotonic()
        while time.monotonic() - provisioned < 540:
            tick(run)
            response = cli('show', 'instance', instance)
            info = response.get('instances') or response
            status = info.get('actual_status')
            save(run / 'instance.json', {k:info.get(k) for k in
                 ('id','gpu_name','num_gpus','machine_id','actual_status','intended_status','dph_total','start_date','cuda_max_good')})
            if status == 'running':
                break
            if status in ('exited', 'unknown', 'offline') or info.get('intended_status') == 'stopped':
                raise RuntimeError(f'Vast instance failed during provisioning: {status}')
            time.sleep(5)
        else:
            raise TimeoutError('Vast did not finish provisioning in nine minutes')
        url = urlsplit(cli('ssh-url', instance))
        if url.scheme != 'ssh' or not url.hostname or not url.port or not url.username:
            raise RuntimeError('Vast did not return an SSH connection')
        identity = ['-F', '/dev/null', '-i', str(key), '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
                    '-o', 'StrictHostKeyChecking=accept-new', '-o', f'UserKnownHostsFile={run}/known_hosts',
                    '-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=8', '-o', 'ServerAliveCountMax=2']
        remote = f'{url.username}@{url.hostname}'
        ssh = ['ssh', *identity, '-p', str(url.port), remote]
        for attempt in range(8):
            try:
                code = run_command(run, [*ssh, 'command -v python3 && command -v vllm && nvidia-smi -L'],
                                   14, f'ssh-probe-{attempt}', check=False)
            except TimeoutError:
                code = 255
            if code == 0:
                break
            if attempt == 0:
                with (run / 'provider-ssh-error.log').open('wb') as log:
                    try:
                        subprocess.run(['vastai', 'logs', str(instance), '--tail', '50', '--raw'],
                                       stdout=log, stderr=subprocess.STDOUT, timeout=15, env=globals().get('ENV'))
                    except subprocess.TimeoutExpired:
                        pass
            if code != 255:
                raise RuntimeError(f'Instance SSH succeeded but the vLLM/GPU probe exited {code}')
            time.sleep(4)
        else:
            raise RuntimeError('Instance SSH remained unavailable after waiting for startup')
        bench = ROOT / 'benchmarks/nemotron-3.5-decision-8b'
        run_command(run, ['scp', *identity, '-P', str(url.port),
                         str(bench / 'run_same_gpu.sh'), str(bench / 'replay_vllm.py'),
                         str(ROOT / 'four-model-data-20261026.zip'),
                         remote + ':/workspace/decision-benchmark/'], 75, 'upload')
        for config in ('nemotron-accuracy','nemotron-throughput'):
            print(f'Running {config} on instance {instance}.', flush=True)
            command = ('cd /workspace/decision-benchmark && bash run_same_gpu.sh '
                       'four-model-data-20261026.zip results ' + shlex.quote(IMAGE) + ' ' + config)
            try:
                exit_code = run_command(run, [*ssh, command], 2000, config, check=False)
            except BaseException:
                try:
                    export_results(run, ssh, [config])
                except Exception as error:
                    print(f'Partial export failed: {error}', flush=True)
                raise
            selected.append(config)
            export_results(run, ssh, selected)
            if exit_code != 0:
                raise RuntimeError(f'{config} failed with exit {exit_code}; partial results exported')
    finally:
        if (run / 'watchdog-ready').exists():
            (run / 'destroy-now').touch()
            for _ in range(49):
                if (run / 'cleanup.json').exists():
                    break
                time.sleep(1)
            else:
                print('Cleanup still pending in watchdog; check its log.', flush=True)
        if key_id is not None and ((run / 'cleanup.json').exists() or not (run / 'watchdog-ready').exists()):
            revoked = cli('delete', 'ssh-key', key_id)
            keys = cli('show', 'ssh-keys')
            save(run / 'ssh-cleanup.json', {'confirmed_absent': not any(int(k['id']) == key_id and not k.get('deleted_at') for k in keys)})
        print(f'Campaign files: {run}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--watchdog', type=Path)
    parser.add_argument('--offers', type=Path, help='Fresh JSON search results from the Vast CLI')
    parser.add_argument('--allowance', type=Decimal, help='USD remaining after reserving prior campaign costs')
    parser.add_argument('--offer-id', type=int)
    parser.add_argument('--registered-key', type=Path)
    parser.add_argument('--proxy-ssh', action='store_true', help='Use Vast.ai proxy SSH when direct ports are unavailable')
    args = parser.parse_args()
    if args.watchdog:
        watchdog(args.watchdog)
    else:
        def interrupted(number, _):
            raise KeyboardInterrupt(f'Signal {signal.Signals(number).name}')
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGHUP, interrupted)
        if not args.offers or not args.offer_id or not args.allowance or not 0 < args.allowance <= 3:
            parser.error('Supply --offers, --offer-id, and --allowance in (0, 3].')
        controller(args.offers, args.offer_id, args.registered_key, args.allowance, args.proxy_ssh)
