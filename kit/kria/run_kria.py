#!/usr/bin/env python3
"""K1: reference layer on the Kria KV260 CPU at 666 and 1333 MHz (see PROTOCOL_K1.md).

Runs the archived EXP006 benchmark source and campaign driver unchanged (hash checked),
logs the INA260 at U14 every 5 ms, and estimates energy per training update and per
inference above idle and in total, in paired blocks at the two CPU frequencies.

    sudo -v && ~/mlb-venv/bin/python -u run_kria.py smoke
    sudo -v && ~/mlb-venv/bin/python -u run_kria.py campaign

Only the clock helper runs as root. It pins the CPU frequency, reports the active FPGA
app (xmutil listapps) and restores the original cpufreq policy when the runner exits.
"""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys
import tarfile
import time
import traceback

HERE = Path(__file__).resolve().parent
FREQUENCIES = (666_666, 1_333_333)
BLOCKS = 8
ORDER = tuple(FREQUENCIES if b % 2 else FREQUENCIES[::-1] for b in range(1, BLOCKS + 1))
TARGETS = (4, 8, 12, 20)
PAIRS = 'openblas:1:0@train,openblas:1:0@infer'
SEED = 261202100
POLL_MS = 5.0
FPGA_APP = 'kv260-benchmark-b4096'
MAX_GAP_S = 0.05
MAX_TEMP_C = 80.0
FREQ_TOL = 0.02
FREQ_FRACTION = 0.95
FAKE = os.environ.get('MLB_KRIA_FAKE') == '1'  # off-board test only: no sudo, fake sensor and helper
T975 = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912,
        7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139, 11: 2.200985, 12: 2.178813,
        13: 2.160369, 14: 2.144787, 15: 2.131450}
ARCHIVED_SOURCE = {
    'e4_cpu_bench_pi5.cpp': 'd4980941f9c43461632e9852c11847bc8eff23384f58a6bc931debf2a01612e6',
    'campaign_pi5.py': '4aac7cf3cccf8b5a5c1987acdfeebc6607f22eeeef7f80dbdd3308d0b216ebce',
    'validate_outputs.py': 'f3cb8b3e276207eb1f4dd32fc8412e14b118f57e2921939f67158d351aaf2ff0',
}
OPERAND_HASHES = {
    'X.f32le.bin': '6fcdc9ed7570e0e5a30cc2f7b62c51627fc79e92ac9ed9e34ebb26bc7e11485e',
    'Y.f32le.bin': 'cfc6c1ef560a9c53172054dfbf01358d73b8209f852116e58fe59de07701a27f',
    'W0.f32le.bin': '013ee2f7fd80cdac3d056009d23c629990a46e5431c478cf9e472329db2c604b',
    'W_infer.f32le.bin': 'cfcbc8d793bc598716cc8ad02d91894ea5c4a8e1a6bd0db397706211c10a93f5',
    'X_infer_bank.f32le.bin': 'bacd3a02f5a88fd25dd22a9b470d01253eb2df4c1d0b6910543bb84086b48774',
    'eta_eff.f32le.bin': '503eaa851ba8295078b7662b53dba9018868b95b18cf93a8b691e5d787bb5b35',
}

# Root child. Reads one command per line: a frequency in kHz, or "apps".
# Restores the saved cpufreq policy on stdin EOF or signal.
CLOCK_HELPER = r'''
from pathlib import Path
import json, signal, subprocess, sys, time
P = Path('/sys/devices/system/cpu/cpufreq/policy0')
ALLOWED = {666666, 1333333}
def rd(k): return (P/k).read_text().strip()
def wait(k, v, timeout=5.0):
    # cpufreq applies min and max limits from a work queue, so read back until the value holds.
    end = time.monotonic() + timeout
    while rd(k) != str(v):
        if time.monotonic() > end:
            raise RuntimeError(f'{k} stayed at {rd(k)}, requested {v}')
        time.sleep(0.01)
def wr(k, v, check=None):
    (P/k).write_text(str(v))
    wait(check or k, v)
keys = ('scaling_governor', 'scaling_min_freq', 'scaling_max_freq')
original = {k: rd(k) for k in keys}
original['scaling_setspeed'] = rd('scaling_setspeed') if original['scaling_governor'] == 'userspace' else None
lo, hi = rd('cpuinfo_min_freq'), rd('cpuinfo_max_freq')
def apps():
    out = subprocess.run(['xmutil', 'listapps'], capture_output=True, text=True, timeout=60).stdout
    active = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[0] != 'Accelerator' and parts[-1].rstrip(',') != '-1':
            active.append(parts[0])
    return dict(active=active, listapps=out)
def stop(*_): raise SystemExit(1)
signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
print(json.dumps(dict(original=original, apps=apps())), flush=True)
changed = False
try:
    for line in sys.stdin:
        line = line.strip()
        if line == 'apps':
            print(json.dumps(apps()), flush=True); continue
        khz = int(line)
        if khz not in ALLOWED: raise ValueError('Unsupported frequency')
        changed = True
        wr('scaling_governor', 'userspace')
        wr('scaling_min_freq', lo); wr('scaling_max_freq', hi)
        wr('scaling_setspeed', khz, check='scaling_cur_freq')
        wr('scaling_max_freq', khz); wr('scaling_min_freq', khz)
        time.sleep(0.5)
        state = {k: rd(k) for k in keys}
        state['scaling_cur_freq'] = rd('scaling_cur_freq')
        if state != dict(scaling_governor='userspace', scaling_min_freq=str(khz),
                         scaling_max_freq=str(khz), scaling_cur_freq=str(khz)):
            raise RuntimeError(f'Policy differs from request: {state}')
        print(json.dumps(state), flush=True)
finally:
    if changed:
        wr('scaling_min_freq', lo); wr('scaling_max_freq', hi)
        if original['scaling_governor'] == 'userspace':
            wr('scaling_setspeed', original['scaling_setspeed'], check='scaling_cur_freq')
        else:
            wr('scaling_governor', original['scaling_governor'])
        wr('scaling_max_freq', original['scaling_max_freq']); wr('scaling_min_freq', original['scaling_min_freq'])
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, data):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def check_hashes(folder, hashes):
    for name, digest in hashes.items():
        if sha(folder / name) != digest:
            raise RuntimeError(f'Hash mismatch for {folder / name}')


def command(argv, timeout=30):
    return subprocess.check_output(argv, text=True, timeout=timeout).strip()


def ina260_dir():
    for d in sorted(Path('/sys/bus/iio/devices').glob('iio:device*')):
        try:
            if (d / 'name').read_text().strip() == 'ina260':
                return d
        except OSError:
            pass
    raise RuntimeError('INA260 IIO device not found')


def ina260_settings():
    if FAKE:
        return dict(name='fake')
    d = ina260_dir()
    return {k: (d / k).read_text().strip() for k in
            ('name', 'label', 'in_oversampling_ratio', 'in_sampling_frequency', 'in_voltage1_integration_time',
             'in_current0_integration_time', 'in_power2_scale')}


def board_model():
    if FAKE:
        return 'FAKE KV260 (off-board test)'
    return Path('/sys/firmware/devicetree/base/model').read_text().strip('\0')


def board_state():
    def rd(p):
        try:
            return Path(p).read_text().strip()
        except OSError as e:
            return f'unavailable ({e.__class__.__name__})'
    return dict(time_utc=datetime.now(timezone.utc).isoformat(),
                fpga_state=rd('/sys/class/fpga_manager/fpga0/state'),
                loadavg=rd('/proc/loadavg'),
                who=subprocess.run(['who'], capture_output=True, text=True).stdout.splitlines(),
                cpufreq={k: rd(f'/sys/devices/system/cpu/cpufreq/policy0/{k}')
                         for k in ('scaling_governor', 'scaling_cur_freq')})


class Helper:
    def __init__(self, process):
        self.p = process

    def ask(self, line):
        try:
            self.p.stdin.write(f'{line}\n')
            self.p.stdin.flush()
            reply = self.p.stdout.readline()
        except BrokenPipeError:
            reply = ''
        if not reply:
            raise RuntimeError('Clock helper exited. See clock_helper.stderr.')
        return json.loads(reply)

    def check_app(self):
        apps = self.ask('apps')
        if apps['active'] != [FPGA_APP]:
            raise RuntimeError(f'Active FPGA app changed: {apps["active"]}')
        return apps


FAKE_HELPER = r'''
import json, os, sys
f = os.environ['MLB_KRIA_FAKE_FREQ']
open(f, 'w').write('1333333')
orig = dict(scaling_governor='userspace', scaling_min_freq='333333', scaling_max_freq='1333333', scaling_setspeed='1333333')
apps = dict(active=['kv260-benchmark-b4096'], listapps='fake')
print(json.dumps(dict(original=orig, apps=apps)), flush=True)
for line in sys.stdin:
    line = line.strip()
    if line == 'apps':
        print(json.dumps(apps), flush=True); continue
    open(f, 'w').write(line)
    print(json.dumps(dict(scaling_governor='userspace', scaling_min_freq=line, scaling_max_freq=line, scaling_cur_freq=line)), flush=True)
'''


def policy_state():
    if FAKE:
        return dict(scaling_governor='userspace', scaling_min_freq='333333', scaling_max_freq='1333333')
    policy = Path('/sys/devices/system/cpu/cpufreq/policy0')
    return {k: (policy / k).read_text().strip() for k in ('scaling_governor', 'scaling_min_freq', 'scaling_max_freq')}


@contextmanager
def helper(out):
    argv = ([sys.executable, '-u', '-c', FAKE_HELPER] if FAKE
            else ['sudo', '-n', sys.executable, '-u', '-c', CLOCK_HELPER])
    with (out / 'clock_helper.stderr').open('w') as log:
        process = subprocess.Popen(argv,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)
        original = None
        try:
            first = process.stdout.readline()
            if not first:
                raise RuntimeError('Clock helper did not start. Run sudo -v first. See clock_helper.stderr.')
            start = json.loads(first)
            original = start['original']
            save(out / 'original_policy.json', start)
            if start['apps']['active'] != [FPGA_APP]:
                raise RuntimeError(f'Expected active FPGA app {FPGA_APP}, found {start["apps"]["active"]}')
            yield Helper(process)
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                code = process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait()
                raise
            for _ in range(50):  # limits settle from a work queue
                state = policy_state()
                restored = original is None or all(state[k] == original[k] for k in state)
                if restored:
                    break
                time.sleep(0.1)
            save(out / 'restored_policy.json', state)
            if code or not restored:
                raise RuntimeError('Clock helper failed or original policy was not restored. See clock_helper.stderr.')


def acquire(folder, src, binary, operands, block, khz, smoke):
    timing = (['--targets', '2,4', '--warmup', '1', '--settle', '2', '--ref', '4', '--gap', '0.5']
              if smoke else ['--targets', ','.join(map(str, TARGETS)), '--warmup', '20',
                             '--settle', '30', '--ref', '60', '--gap', '3'])
    power = folder / 'telemetry.csv'
    args = [sys.executable, str(src / 'campaign_pi5.py'), '--out', str(folder),
            '--bin', str(binary), '--operands', str(operands), '--seed', str(SEED + block),
            '--blocks', '1', '--pairs', PAIRS, *timing]
    save(folder / 'command.json', args)
    with (folder / 'logger.log').open('w') as llog, (folder / 'campaign.log').open('w') as clog:
        logger = subprocess.Popen([sys.executable, str(HERE / 'ina260_logger.py'), '--out', str(power),
                                   '--interval-ms', str(POLL_MS), *(['--fake'] if FAKE else [])],
                                  stdout=llog, stderr=subprocess.STDOUT)
        try:
            time.sleep(3)
            if logger.poll() is not None or len(rows(power)) < 100:
                raise RuntimeError('INA260 logger failed to start')
            print(f'Block {block}, {khz / 1e3:.0f} MHz', flush=True)
            with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as job:
                try:
                    for line in job.stdout:
                        print(line, end='', flush=True)
                        clog.write(line)
                        clog.flush()
                except BaseException:
                    job.terminate()
                    raise
                if job.wait():
                    raise RuntimeError(f'Campaign failed. See {folder / "campaign.log"}')
            time.sleep(2)
        finally:
            if logger.poll() is None:
                logger.send_signal(2)
                try:
                    logger.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    logger.kill()
                    logger.wait()


def integrate(t, p, s, e):
    """Trapezoid integral of p over [s, e], interpolating at the window edges (as analyze_pi5)."""
    import numpy as np
    if not (t[0] <= s < e <= t[-1]):
        raise ValueError('telemetry does not cover the window')
    inner = (t > s) & (t < e)
    tt = np.concatenate([[s], t[inner], [e]])
    pp = np.concatenate([[np.interp(s, t, p)], p[inner], [np.interp(e, t, p)]])
    return float(np.sum(0.5 * (pp[1:] + pp[:-1]) * np.diff(tt))), int(inner.sum())


def slope(x, y):
    import numpy as np
    return float(np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)[0])


def analyze(folder, block, khz, targets):
    import numpy as np
    records = rows(folder / 'telemetry.csv')
    times = np.array([int(r['mono_ns']) for r in records], dtype=np.int64)
    power = np.array([float(r['power_W']) for r in records])
    freq = np.array([float(r['cpu0_freq_MHz']) for r in records])
    temp = np.array([[float(r[f'temp{i}_C']) for i in (1, 2, 3)] for r in records])
    if len(times) < 100 or np.any(np.diff(times) <= 0) or not np.isfinite(power).all() or np.any(power <= 0):
        raise RuntimeError('Invalid INA260 trace')
    time_s = (times - times[0]) / 1e9
    markers = rows(folder / 'markers.csv')
    output, slopes = [], []
    for op in ('train', 'infer'):
        selected = [m for m in markers if m['op'] == op]
        if len(selected) != len(targets) + 2:
            raise RuntimeError(f'Unexpected marker count for {op}')
        if any(m['config'] != 'openblas_t1' or m['block'] != '1' or m['shape'] != 'exp006' for m in selected):
            raise RuntimeError(f'Unexpected configuration in {op} markers')
        windows = {}
        for m in selected:
            start, end = ((int(m[k]) - times[0]) / 1e9 for k in ('start_mono_ns', 'end_mono_ns'))
            first = max(np.searchsorted(time_s, start, 'right') - 1, 0)
            last = np.searchsorted(time_s, end, 'left') + 1
            seg = slice(first, last)
            if not (time_s[0] <= start < end <= time_s[-1]) or np.max(np.diff(time_s[seg])) > MAX_GAP_S:
                raise RuntimeError(f'Incomplete telemetry for {m["run_id"]}')
            gross, samples = integrate(time_s, power, start, end)
            duration = end - start
            midpoint = (start + end) / 2
            inside = (time_s >= start) & (time_s <= end)
            tmax = float(np.nanmax(temp[inside]))
            if not tmax < MAX_TEMP_C:
                raise RuntimeError(f'Temperature limit exceeded or unreadable in {m["run_id"]}: {tmax}')
            if m['kind'] == 'ref':
                windows[m['label']] = (midpoint, gross / duration)
                continue
            if m['valid'] != '1':
                raise RuntimeError(f'Numerical check failed: {m["run_id"]}')
            f_in = freq[inside]
            target = khz / 1e3
            if not np.isfinite(f_in).all() or np.mean(abs(f_in - target) <= FREQ_TOL * target) < FREQ_FRACTION:
                raise RuntimeError(f'Requested frequency did not hold: {m["run_id"]}')
            output.append(dict(block=block, frequency_kHz=khz, operation=op, run_id=m['run_id'],
                               target_s=float(m['target_s']), N=int(m['N']), duration_s=duration,
                               midpoint_s=midpoint, gross_J=gross, samples=samples,
                               mean_power_W=gross / duration, max_temp_C=tmax,
                               min_freq_MHz=float(f_in.min()), max_freq_MHz=float(f_in.max())))
        active = [r for r in output if r['operation'] == op]
        if sorted(r['target_s'] for r in active) != list(targets):
            raise RuntimeError(f'Unexpected target lengths for {op}')
        t0, p0 = windows['pre']
        t1, p1 = windows['post']
        for r in active:
            r['reference_W'] = p0 + (p1 - p0) * (r['midpoint_s'] - t0) / (t1 - t0)
            r['net_J'] = r['gross_J'] - r['reference_W'] * r['duration_s']
        n = [r['N'] for r in active]
        slopes.append(dict(block=block, frequency_kHz=khz, operation=op, pre_idle_W=p0, post_idle_W=p1,
                           net_uJ=1e6 * slope(n, [r['net_J'] for r in active]),
                           gross_uJ=1e6 * slope(n, [r['gross_J'] for r in active]),
                           time_us=1e6 * slope(n, [r['duration_s'] for r in active])))
    write_csv(folder / 'integrated_runs.csv', output)
    return slopes


def add_common_reference(slopes):
    for block in sorted({s['block'] for s in slopes}):
        for op in ('train', 'infer'):
            pair = [s for s in slopes if (s['block'], s['operation']) == (block, op)]
            ref = mean(s[k] for s in pair for k in ('pre_idle_W', 'post_idle_W'))
            for s in pair:
                s['common_reference_W'] = ref
                s['common_net_uJ'] = s['gross_uJ'] - ref * s['time_us']


def summarize(slopes, key):
    idx = {(s['block'], s['frequency_kHz'], s['operation']): s for s in slopes}
    blocks = sorted({s['block'] for s in slopes})
    lo_f, hi_f = FREQUENCIES

    def interval(values):
        c = mean(values)
        h = T975[len(values) - 1] * stdev(values) / math.sqrt(len(values))
        return [c - h, c + h]

    out = {}
    for op in ('train', 'infer', 'sum'):
        e = {f: [sum(idx[b, f, o][key] for o in ('train', 'infer')) if op == 'sum' else idx[b, f, op][key]
                 for b in blocks] for f in FREQUENCIES}
        delta = [a - b for a, b in zip(e[lo_f], e[hi_f])]
        out[op] = dict(mean_666=mean(e[lo_f]), mean_1333=mean(e[hi_f]),
                       ci95_666=interval(e[lo_f]), ci95_1333=interval(e[hi_f]),
                       paired_666_minus_1333=delta, mean_delta=mean(delta), ci95_delta=interval(delta))
    return out


def run_block(out, h, src, binary, operands, block, khz, smoke, targets, attempt):
    folder = out / f'block_{block}_{khz // 1000}MHz'
    if folder.exists():
        folder.rename(out / f'failed_block_{block}_{khz // 1000}MHz_attempt{attempt - 1}')
    folder.mkdir()
    save(folder / 'state_before.json', dict(policy=h.ask(khz), apps=h.check_app()['active'], board=board_state()))
    acquire(folder, src, binary, operands, block, khz, smoke)
    save(folder / 'state_after.json', dict(apps=h.check_app()['active'], board=board_state()))
    return analyze(folder, block, khz, targets)


def campaign(root, phase):
    smoke = phase == 'smoke'
    src, operands = HERE / 'src', HERE / 'operands' / 'canonical'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = root / f'k1_kria_{phase}_{stamp}'
    out.mkdir(parents=True)
    print(f'Output: {out}', flush=True)
    status = 'incomplete'
    try:
        for p in (Path(__file__), HERE / 'ina260_logger.py', HERE / 'PROTOCOL_K1.md'):
            shutil.copyfile(p, out / p.name)
        for name in ARCHIVED_SOURCE:
            shutil.copyfile(src / name, out / name)
        binary = out / 'e4_cpu_bench_kria'
        build = ['g++', '-O3', '-std=c++17', '-mcpu=native', str(src / 'e4_cpu_bench_pi5.cpp'),
                 '-o', str(binary), '-lopenblas']
        if FAKE:
            build = build[:3] + os.environ['MLB_KRIA_FAKE_BUILD'].split() + build[4:]
        subprocess.run(build, check=True)
        targets = (2, 4) if smoke else TARGETS
        order = ORDER[:1] if smoke else ORDER
        save(out / 'manifest.json', dict(
            model=board_model(), phase=phase, fake=FAKE,
            order=order, targets_s=targets, pairs=PAIRS, seed_base=SEED, poll_ms=POLL_MS, fpga_app=FPGA_APP,
            archived_source_hashes=ARCHIVED_SOURCE, operand_hashes=OPERAND_HASHES,
            runner_sha256=sha(__file__), logger_sha256=sha(HERE / 'ina260_logger.py'),
            protocol_sha256=sha(HERE / 'PROTOCOL_K1.md'),
            binary_sha256=sha(binary), build=build, compiler=command(['g++', '--version']),
            linked_libraries=command(['ldd', str(binary)]), python=sys.version,
            openblas_library=str(Path('/lib/aarch64-linux-gnu/libopenblas.so.0').resolve()) if not FAKE else 'fake',
            kernel=command(['uname', '-a']), boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            ina260=ina260_settings(),
            reference='Per frequency, per operation, interpolated pre and post idle windows',
            common_reference_sensitivity='Mean of all four idle windows within each block and operation',
            max_gap_s=MAX_GAP_S, max_temp_C=MAX_TEMP_C, freq_tolerance=FREQ_TOL, freq_fraction=FREQ_FRACTION))
        slopes, retries = [], []
        with helper(out) as h:
            for block, sequence in enumerate(order, 1):
                for khz in sequence:
                    for attempt in (1, 2):
                        try:
                            slopes.extend(run_block(out, h, src, binary, operands, block, khz, smoke, targets, attempt))
                            break
                        except (RuntimeError, ValueError) as error:
                            if attempt == 2 or h.p.poll() is not None:
                                raise
                            retries.append(dict(block=block, frequency_kHz=khz, error=str(error)))
                            save(out / 'retries.json', retries)
                            print(f'Block {block} at {khz // 1000} MHz failed: {error}. Repeating once.', flush=True)
                    write_csv(out / 'block_slopes.csv', slopes)
        status = 'complete_smoke' if smoke else 'complete_campaign'
        summary = dict(status=status, measured_runs=len(slopes) * len(targets), retries=retries)
        if not smoke:
            add_common_reference(slopes)
            write_csv(out / 'block_slopes.csv', slopes)
            summary['net_energy_uJ'] = summarize(slopes, 'net_uJ')
            summary['gross_energy_uJ'] = summarize(slopes, 'gross_uJ')
            summary['time_us'] = summarize(slopes, 'time_us')
            summary['common_reference_sensitivity_uJ'] = summarize(slopes, 'common_net_uJ')
        save(out / 'summary.json', summary)
        print(json.dumps(summary, indent=2), flush=True)
    except BaseException:
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        (out / 'status.txt').write_text(status + '\n')
        archive = out.with_suffix('.tar.gz')
        with tarfile.open(archive, 'w:gz') as tar:
            tar.add(out, arcname=out.name)
        latest = root / f'k1_kria_{phase}_latest.tar.gz'
        staging = out.with_suffix('.tmp')
        shutil.copyfile(archive, staging)
        staging.replace(latest)
        print(f'Archive: {latest}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'campaign'))
    args = parser.parse_args()
    model = board_model()
    if 'KV260' not in model:
        raise RuntimeError(f'Expected a Kria KV260, found {model}')
    check_hashes(HERE / 'src', ARCHIVED_SOURCE)
    check_hashes(HERE / 'operands' / 'canonical', OPERAND_HASHES)
    root = HERE / 'results'
    root.mkdir(exist_ok=True)
    with (root / '.k1.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign(root, args.phase)


if __name__ == '__main__':
    main()
