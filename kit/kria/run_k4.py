#!/usr/bin/env python3
"""K4: the K1 reference work served at a fixed period on the Kria KV260 (see PROTOCOL_K4.md).

Each request runs N training updates and one inference, and starts every P seconds on an absolute
schedule. Energy on the 5 V rail is integrated over each full period and over each request's active
window, at 0.67 and 1.33 GHz in paired blocks. The board stays powered between requests.

    sudo -v && ~/mlb-venv/bin/python -u run_k4.py smoke
    sudo -v && ~/mlb-venv/bin/python -u run_k4.py experiment

Reuses the K1 clock helper, logger, FPGA check and integration from run_kria.py, imported unchanged.
"""
import argparse
from datetime import datetime, timezone
import fcntl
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

import run_kria as k1

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'src'))
import validate_outputs as V  # noqa: E402

FAKE = k1.FAKE
FREQUENCIES = k1.FREQUENCIES
BLOCKS = 8
ORDER = tuple(FREQUENCIES if b % 2 else FREQUENCIES[::-1] for b in range(1, BLOCKS + 1))
EXPERIMENT = dict(period_s=10.0, updates=9000, requests=24, warmup_requests=3, settle_s=30, ref_s=60, gap_s=3)
SMOKE = dict(period_s=2.0, updates=2000, requests=3, warmup_requests=1, settle_s=2, ref_s=4, gap_s=0.5)
EQUIVALENCE_MARGIN = 0.02  # fraction of energy per period at 1.33 GHz
FILES = ('run_k4.py', 'run_kria.py', 'ina260_logger.py', 'PROTOCOL_K4.md', 'src/k4_periodic.cpp',
         'src/validate_outputs.py')


def mono():
    return time.monotonic_ns()


def cpuidle():
    out = {}
    for cpu in sorted(Path('/sys/devices/system/cpu').glob('cpu[0-9]*')):
        for state in sorted((cpu / 'cpuidle').glob('state*')):
            try:
                out[f'{cpu.name}/{state.name}'] = {k: (state / k).read_text().strip()
                                                    for k in ('name', 'usage', 'time')}
            except OSError:
                pass
    return out


def acquire(folder, binary, operands, cfg):
    power = folder / 'telemetry.csv'
    marks = []
    with (folder / 'logger.log').open('w') as llog, (folder / 'requests.log').open('w') as rlog:
        logger = subprocess.Popen([sys.executable, str(HERE / 'ina260_logger.py'), '--out', str(power),
                                   '--interval-ms', str(k1.POLL_MS), *(['--fake'] if FAKE else [])],
                                  stdout=llog, stderr=subprocess.STDOUT)
        try:
            time.sleep(3)
            if logger.poll() is not None or len(k1.rows(power)) < 100:
                raise RuntimeError('INA260 logger failed to start')
            time.sleep(cfg['settle_s'])
            s = mono(); time.sleep(cfg['ref_s']); marks.append(('pre', s, mono()))
            time.sleep(cfg['gap_s'])
            argv = [str(binary), '--operands', str(operands), '--updates', str(cfg['updates']),
                    '--period-s', str(cfg['period_s']), '--requests', str(cfg['requests']),
                    '--warmup-requests', str(cfg['warmup_requests']),
                    '--marker-out', str(folder / 'requests.csv'), '--output-out', str(folder / 'final_W.f32le.bin'),
                    '--w1-out', str(folder / 'W1.f32le.bin'), '--infer-out', str(folder / 'infer_bank.f32le.bin')]
            k1.save(folder / 'command.json', argv)
            code = subprocess.run(argv, stdout=rlog, stderr=subprocess.STDOUT).returncode
            if code:
                raise RuntimeError(f'Request program failed. See {folder / "requests.log"}')
            time.sleep(cfg['gap_s'])
            s = mono(); time.sleep(cfg['ref_s']); marks.append(('post', s, mono()))
            time.sleep(2)
        finally:
            if logger.poll() is None:
                logger.send_signal(2)
                try:
                    logger.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    logger.kill()
                    logger.wait()
    k1.write_csv(folder / 'idle_windows.csv', [dict(label=l, start_mono_ns=a, end_mono_ns=b) for l, a, b in marks])


def analyze(folder, block, khz, cfg, operands):
    import numpy as np
    records = k1.rows(folder / 'telemetry.csv')
    times = np.array([int(r['mono_ns']) for r in records], dtype=np.int64)
    power = np.array([float(r['power_W']) for r in records])
    freq = np.array([float(r['cpu0_freq_MHz']) for r in records])
    temp = np.array([[float(r[f'temp{i}_C']) for i in (1, 2, 3)] for r in records])
    if len(times) < 100 or np.any(np.diff(times) <= 0) or not np.isfinite(power).all() or np.any(power <= 0):
        raise RuntimeError('Invalid INA260 trace')
    t = (times - times[0]) / 1e9
    sec = lambda ns: (int(ns) - times[0]) / 1e9

    def energy(s, e, label):
        first = max(np.searchsorted(t, s, 'right') - 1, 0)
        last = np.searchsorted(t, e, 'left') + 1
        if not (t[0] <= s < e <= t[-1]) or np.max(np.diff(t[first:last])) > k1.MAX_GAP_S:
            raise RuntimeError(f'Incomplete telemetry for {label}')
        inside = (t >= s) & (t <= e)
        tmax = float(np.nanmax(temp[inside]))
        if not tmax < k1.MAX_TEMP_C:
            raise RuntimeError(f'Temperature limit exceeded or unreadable in {label}: {tmax}')
        return k1.integrate(t, power, s, e)[0], inside

    ops = V.load(operands)
    checks = dict(train=V.check_train(ops, folder / 'W1.f32le.bin', folder / 'final_W.f32le.bin'),
                  infer=V.check_infer(ops, folder / 'infer_bank.f32le.bin'))
    checks['infer'].pop('final_rel_to_Wstar', None)  # not defined for inference (NaN)
    k1.save(folder / 'numerical_checks.json', checks)
    if not (checks['train']['valid'] and checks['infer']['valid']):
        raise RuntimeError('Numerical check failed')
    idle = {}
    for w in k1.rows(folder / 'idle_windows.csv'):
        s, e = sec(w['start_mono_ns']), sec(w['end_mono_ns'])
        idle[w['label']] = ((s + e) / 2, energy(s, e, f'{w["label"]} idle window')[0] / (e - s))
    (t0, p0), (t1, p1) = idle['pre'], idle['post']
    out = []
    target = khz / 1e3
    for r in k1.rows(folder / 'requests.csv'):
        if r['scored'] != '1':
            continue
        if r['overrun'] != '0':
            raise RuntimeError(f'Request {r["request"]} overran its period')
        ps, pe = sec(r['period_start_mono_ns']), sec(r['period_end_mono_ns'])
        s, e = sec(r['start_mono_ns']), sec(r['end_mono_ns'])
        e_period, _ = energy(ps, pe, f'period {r["request"]}')
        e_active, inside = energy(s, e, f'request {r["request"]}')
        f_in = freq[inside]
        if not np.isfinite(f_in).all() or np.mean(abs(f_in - target) <= k1.FREQ_TOL * target) < k1.FREQ_FRACTION:
            raise RuntimeError(f'Requested frequency did not hold in request {r["request"]}')
        ref = p0 + (p1 - p0) * ((s + e) / 2 - t0) / (t1 - t0)
        active = e - s
        out.append(dict(block=block, frequency_kHz=khz, request=int(r['request']), active_s=active,
                        period_J=e_period, active_J=e_active, active_above_idle_J=e_active - ref * active,
                        between_W=(e_period - e_active) / (pe - ps - active), reference_W=ref,
                        start_delay_ms=(s - ps) * 1e3))
    if len(out) != cfg['requests']:
        raise RuntimeError('Unexpected number of scored requests')
    k1.write_csv(folder / 'integrated_requests.csv', out)
    unit = dict(block=block, frequency_kHz=khz, pre_idle_W=p0, post_idle_W=p1)
    for key in ('period_J', 'active_J', 'active_above_idle_J', 'active_s', 'between_W', 'start_delay_ms'):
        unit[key] = mean(r[key] for r in out)
    return unit


def summarize(units):
    idx = {(u['block'], u['frequency_kHz']): u for u in units}
    blocks = sorted({u['block'] for u in units})
    lo, hi = FREQUENCIES

    def interval(values):
        c = mean(values)
        h = k1.T975[len(values) - 1] * stdev(values) / math.sqrt(len(values))
        return [c - h, c + h]

    out = {}
    for key in ('period_J', 'active_J', 'active_above_idle_J', 'active_s', 'between_W', 'pre_idle_W', 'post_idle_W'):
        a = [idx[b, lo][key] for b in blocks]
        c = [idx[b, hi][key] for b in blocks]
        d = [x - y for x, y in zip(a, c)]
        out[key] = dict(mean_666=mean(a), mean_1333=mean(c), paired_666_minus_1333=d,
                        mean_delta=mean(d), ci95_delta=interval(d))
    ref = out['period_J']['mean_1333']
    rel = [x / ref for x in out['period_J']['ci95_delta']]
    out['period_relative'] = dict(ci95_delta=rel, margin=EQUIVALENCE_MARGIN,
                                  equivalent=bool(-EQUIVALENCE_MARGIN < rel[0] and rel[1] < EQUIVALENCE_MARGIN))
    a = out['active_J']
    out['active_saving_at_1333'] = 1 - a['mean_1333'] / a['mean_666']
    p = out['period_J']
    out['period_saving_at_1333'] = 1 - p['mean_1333'] / p['mean_666']
    return out


def run_unit(out, h, binary, operands, block, khz, cfg, attempt):
    folder = out / f'block_{block}_{khz // 1000}MHz'
    if folder.exists():
        folder.rename(out / f'failed_block_{block}_{khz // 1000}MHz_attempt{attempt - 1}')
    folder.mkdir()
    print(f'Block {block}, {khz / 1e3:.0f} MHz', flush=True)
    k1.save(folder / 'state_before.json', dict(policy=h.ask(khz), apps=h.check_app()['active'],
                                               board=k1.board_state(), cpuidle=cpuidle()))
    acquire(folder, binary, operands, cfg)
    k1.save(folder / 'state_after.json', dict(apps=h.check_app()['active'], board=k1.board_state(), cpuidle=cpuidle()))
    return analyze(folder, block, khz, cfg, operands)


def experiment(root, phase):
    smoke = phase == 'smoke'
    cfg = SMOKE if smoke else EXPERIMENT
    if FAKE:  # off-board test only: the test BLAS is far slower than OpenBLAS
        cfg = dict(cfg, updates=500)
    operands = HERE / 'operands' / 'canonical'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = root / f'k4_kria_{phase}_{stamp}'
    out.mkdir(parents=True)
    print(f'Output: {out}', flush=True)
    status = 'incomplete'
    try:
        for name in FILES:
            shutil.copyfile(HERE / name, out / Path(name).name)
        binary = out / 'k4_periodic'
        build = ['g++', '-O3', '-std=c++17', '-mcpu=native', str(HERE / 'src' / 'k4_periodic.cpp'),
                 '-o', str(binary), '-lopenblas']
        if FAKE:
            build = build[:3] + os.environ['MLB_KRIA_FAKE_BUILD'].split() + build[4:]
        subprocess.run(build, check=True)
        order = ORDER[:1] if smoke else ORDER
        k1.save(out / 'manifest.json', dict(
            model=k1.board_model(), phase=phase, fake=FAKE, order=order, config=cfg, fpga_app=k1.FPGA_APP,
            poll_ms=k1.POLL_MS, operand_hashes=k1.OPERAND_HASHES, file_hashes={n: k1.sha(HERE / n) for n in FILES},
            binary_sha256=k1.sha(binary), build=build, compiler=k1.command(['g++', '--version']),
            linked_libraries=k1.command(['ldd', str(binary)]), python=sys.version,
            kernel=k1.command(['uname', '-a']), boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            ina260=k1.ina260_settings(), equivalence_margin=EQUIVALENCE_MARGIN,
            max_gap_s=k1.MAX_GAP_S, max_temp_C=k1.MAX_TEMP_C, freq_tolerance=k1.FREQ_TOL,
            freq_fraction=k1.FREQ_FRACTION))
        units, retries = [], []
        with k1.helper(out) as h:
            for block, sequence in enumerate(order, 1):
                for khz in sequence:
                    for attempt in (1, 2):
                        try:
                            units.append(run_unit(out, h, binary, operands, block, khz, cfg, attempt))
                            break
                        except (RuntimeError, ValueError) as error:
                            if attempt == 2 or h.p.poll() is not None:
                                raise
                            retries.append(dict(block=block, frequency_kHz=khz, error=str(error)))
                            k1.save(out / 'retries.json', retries)
                            print(f'Block {block} at {khz // 1000} MHz failed: {error}. Repeating once.', flush=True)
                    k1.write_csv(out / 'units.csv', units)
        status = 'complete_smoke' if smoke else 'complete_experiment'
        summary = dict(status=status, units=len(units), retries=retries)
        if not smoke:
            summary.update(summarize(units))
        k1.save(out / 'summary.json', summary)
        print(json.dumps(summary, indent=2), flush=True)
    except BaseException:
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        (out / 'status.txt').write_text(status + '\n')
        archive = out.with_suffix('.tar.gz')
        with tarfile.open(archive, 'w:gz') as tar:
            tar.add(out, arcname=out.name)
        latest = root / f'k4_kria_{phase}_latest.tar.gz'
        staging = out.with_suffix('.tmp')
        shutil.copyfile(archive, staging)
        staging.replace(latest)
        print(f'Archive: {latest}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'experiment'))
    args = parser.parse_args()
    model = k1.board_model()
    if 'KV260' not in model:
        raise RuntimeError(f'Expected a Kria KV260, found {model}')
    k1.check_hashes(HERE / 'operands' / 'canonical', k1.OPERAND_HASHES)
    root = HERE / 'results'
    root.mkdir(exist_ok=True)
    with (root / '.k1.lock').open('a') as lock:  # same lock as K1: never two experiments at once
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        experiment(root, args.phase)


if __name__ == '__main__':
    main()
