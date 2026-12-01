#!/usr/bin/env python3
"""Matched EXP006 Pi 5 frequency comparison using the installed reference suite."""
import argparse
from contextlib import contextmanager
import csv
import fcntl
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys
import tarfile
import time
import traceback

FREQUENCIES = (1_500_000, 2_400_000)
ORDER = (FREQUENCIES, FREQUENCIES[::-1], FREQUENCIES)
TARGETS = (4, 8, 12, 20)
PAIRS = 'openblas:1:0@train,openblas:1:0@infer'
SOURCE_HASHES = {
    'e4_cpu_bench_pi5.cpp': 'd4980941f9c43461632e9852c11847bc8eff23384f58a6bc931debf2a01612e6',
    'campaign_pi5.py': '4aac7cf3cccf8b5a5c1987acdfeebc6607f22eeeef7f80dbdd3308d0b216ebce',
    'pmic_logger.py': 'cf9b1add6bea3ab16e8dc96f72e9d4a5cf26e900bc8d8baa6650d4b8c0017c0b',
    'analyze_pi5.py': 'f4f9561cdb83c04f774a1bc4eeedd9241e122d5dc07f4364813aeea53b01472e',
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

# This child owns the clock changes and restores the saved policy on pipe EOF.
CLOCK_HELPER = '''
from pathlib import Path
import json
import signal
import sys

policy = Path('/sys/devices/system/cpu/cpufreq/policy0')
gov, low, high = 'scaling_governor', 'scaling_min_freq', 'scaling_max_freq'
original = {key: (policy/key).read_text().strip() for key in (gov, low, high)}
minimum = (policy/'cpuinfo_min_freq').read_text().strip()
def write(key, value):
    (policy/key).write_text(str(value))
def limits(lo, hi):
    write(low, minimum)
    write(high, hi)
    write(low, lo)
def stop(*_):
    raise SystemExit(1)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
print(json.dumps(original), flush=True)
changed = False
try:
    for line in sys.stdin:
        khz = int(line)
        if khz not in (1500000, 2400000):
            raise ValueError('Unsupported frequency')
        changed = True
        limits(khz, khz)
        write(gov, 'performance')
        state = {key: (policy/key).read_text().strip() for key in (gov, low, high)}
        if state != {gov: 'performance', low: str(khz), high: str(khz)}:
            raise RuntimeError(f'Policy differs from request: {state}')
        print(json.dumps(state), flush=True)
finally:
    if changed:
        limits(original[low], original[high])
        write(gov, original[gov])
'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, data):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def check_hashes(folder, hashes):
    for name, digest in hashes.items():
        if sha(folder/name) != digest:
            raise RuntimeError(f'Hash mismatch for {folder/name}')


def command(argv):
    return subprocess.check_output(argv, text=True, timeout=10).strip()


def check_throttle():
    flags = command(['vcgencmd', 'get_throttled'])
    if flags != 'throttled=0x0':
        raise RuntimeError(f'Pi reports {flags}. Preserve the log and check power/cooling.')
    return flags


@contextmanager
def clocks(out):
    with (out/'clock_helper.stderr').open('w') as log:
        process = subprocess.Popen(['sudo','-n',sys.executable,'-u','-c',CLOCK_HELPER],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)
        try:
            original = json.loads(process.stdout.readline())
            save(out/'original_policy.json',original)
            yield process
        finally:
            process.stdin.close()
            try:
                code = process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait()
                raise
            state = {key: (Path('/sys/devices/system/cpu/cpufreq/policy0')/key).read_text().strip()
                     for key in ('scaling_governor','scaling_min_freq','scaling_max_freq')}
            save(out/'restored_policy.json',state)
            if code or ('original' in locals() and state != original):
                raise RuntimeError('Clock helper failed or original policy was not restored. See clock_helper.stderr.')


def set_clock(process, khz):
    process.stdin.write(f'{khz}\n')
    process.stdin.flush()
    return json.loads(process.stdout.readline())


def acquire(folder, source, binary, operands, block, khz, smoke):
    timing = (['--targets','2,4','--warmup','1','--settle','2','--ref','4','--gap','0.5']
              if smoke else ['--targets',','.join(map(str,TARGETS)),'--warmup','20',
                             '--settle','30','--ref','60','--gap','3'])
    power = folder/'telemetry.csv'
    args = [sys.executable, str(source/'campaign_pi5.py'), '--out',str(folder),
            '--bin',str(binary),'--operands',str(operands),'--seed',str(20261113+block),
            '--blocks','1','--pairs',PAIRS,*timing]
    save(folder/'command.json',args)
    with (folder/'pmic.log').open('w') as pmic, (folder/'campaign.log').open('w') as campaign:
        logger = subprocess.Popen([sys.executable,str(source/'pmic_logger.py'),'--out',str(power),
                                   '--interval-ms','100'],stdout=pmic,stderr=subprocess.STDOUT)
        try:
            time.sleep(3)
            if logger.poll() is not None or len(rows(power)) < 4:
                raise RuntimeError('PMIC logger failed to start')
            print(f'Block {block}, {khz/1e6:g} GHz',flush=True)
            with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as job:
                try:
                    for line in job.stdout:
                        print(line,end='',flush=True)
                        campaign.write(line)
                        campaign.flush()
                except BaseException:
                    job.terminate()
                    raise
                if job.wait():
                    raise RuntimeError(f'Campaign failed. See {folder / "campaign.log"}')
            time.sleep(2)
        finally:
            if logger.poll() is None:
                logger.terminate()
                try:
                    logger.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    logger.kill()
                    logger.wait()
    state_lines=(folder/'state_log.txt').read_text().splitlines()
    flags=[line for line in state_lines if line.startswith('vcgencmd get_throttled:')]
    if len(flags)!=6 or any(not line.endswith('throttled=0x0') for line in flags):
        raise RuntimeError('Campaign state log lacks clean throttling checks')


def analyze(folder, block, khz, rail_count, targets, integrate):
    import numpy as np
    from scipy.stats import linregress

    records = rows(folder/'telemetry.csv')
    times = np.array([int(r['mono_ns']) for r in records],dtype=np.int64)
    power = np.array([float(r['power_W']) for r in records])
    freq = np.array([float(r['cpu0_freq_MHz']) for r in records])
    rails = np.array([int(r['n_rails']) for r in records])
    if len(times)<8 or np.any(np.diff(times)<=0) or not np.isfinite(power).all() or np.any(power<=0):
        raise RuntimeError('Invalid PMIC trace')
    time_s = (times-times[0])/1e9
    markers = rows(folder/'markers.csv')
    output, slopes = [], []
    for op in ('train','infer'):
        selected = [m for m in markers if m['op']==op]
        if len(selected)!=len(targets)+2:
            raise RuntimeError(f'Unexpected marker count for {op}')
        if any(m['config']!='openblas_t1' or m['block']!='1' or m['shape']!='exp006' for m in selected):
            raise RuntimeError(f'Unexpected configuration in {op} markers')
        windows = {}
        for m in selected:
            start, end = ((int(m[k])-times[0])/1e9 for k in ('start_mono_ns','end_mono_ns'))
            first = max(np.searchsorted(time_s,start,'right')-1,0)
            last = np.searchsorted(time_s,end,'left')+1
            segment = slice(first,last)
            if (not (time_s[0]<=start<end<=time_s[-1]) or
                np.max(np.diff(time_s[segment]))>1 or np.any(rails[segment]!=rail_count)):
                raise RuntimeError(f'Incomplete telemetry for {m["run_id"]}')
            gross, samples = integrate(time_s,power,start,end)
            if samples<8:
                raise RuntimeError(f'Too few PMIC samples for {m["run_id"]}')
            duration = end-start
            midpoint = (start+end)/2
            if m['kind']=='ref':
                windows[m['label']] = (midpoint,gross/duration)
            else:
                if m['valid']!='1':
                    raise RuntimeError(f'Numerical check failed: {m["run_id"]}')
                active_freq = freq[(time_s>=start)&(time_s<=end)]
                if not np.isfinite(active_freq).all() or np.mean(abs(active_freq-khz/1e3)<=0.02*khz/1e3)<0.95:
                    raise RuntimeError(f'Requested frequency did not hold: {m["run_id"]}')
                output.append(dict(block=block,frequency_kHz=khz,operation=op,run_id=m['run_id'],
                                   target_s=float(m['target_s']),N=int(m['N']),duration_s=duration,
                                   midpoint_s=midpoint,gross_J=gross,samples=samples,
                                   min_freq_MHz=float(min(active_freq)),max_freq_MHz=float(max(active_freq))))
        active = [r for r in output if r['operation']==op]
        if sorted(r['target_s'] for r in active)!=list(targets):
            raise RuntimeError(f'Unexpected target lengths for {op}')
        t0,p0=windows['pre']
        t1,p1=windows['post']
        for r in active:
            ref = p0+(p1-p0)*(r['midpoint_s']-t0)/(t1-t0)
            r['reference_W']=ref
            r['net_J']=r['gross_J']-ref*r['duration_s']
        slopes.append(dict(block=block,frequency_kHz=khz,operation=op,
                           pre_idle_W=p0,post_idle_W=p1,
                           net_uJ=1e6*linregress([r['N'] for r in active],[r['net_J'] for r in active]).slope,
                           gross_uJ=1e6*linregress([r['N'] for r in active],[r['gross_J'] for r in active]).slope,
                           time_us=1e6*linregress([r['N'] for r in active],[r['duration_s'] for r in active]).slope))
    write_csv(folder/'integrated_runs.csv',output)
    return slopes


def add_common_reference(slopes):
    for block in range(1, len(ORDER)+1):
        for operation in ('train','infer'):
            pair = [s for s in slopes if (s['block'],s['operation']) == (block,operation)]
            reference = mean(s[key] for s in pair for key in ('pre_idle_W','post_idle_W'))
            for s in pair:
                s['common_reference_W'] = reference
                s['common_net_uJ'] = s['gross_uJ']-reference*s['time_us']


def summarize(slopes, key):
    indexed = {(s['block'],s['frequency_kHz'],s['operation']):s for s in slopes}
    output = {}
    def interval(values):
        center = mean(values)
        half = 4.302652729696142*stdev(values)/math.sqrt(len(values))
        return [center-half,center+half]

    for op in ('train','infer','sum'):
        entries = {}
        for freq in FREQUENCIES:
            entries[freq] = [
                sum(indexed[b,freq,o][key] for o in ('train','infer')) if op=='sum'
                else indexed[b,freq,op][key] for b in range(1,len(ORDER)+1)]
        delta = [low-high for low,high in zip(*(entries[f] for f in FREQUENCIES))]
        low, high = (entries[f] for f in FREQUENCIES)
        output[op] = dict(mean_uJ_1500=mean(low), mean_uJ_2400=mean(high),
                          nominal_95pct_1500_uJ=interval(low), nominal_95pct_2400_uJ=interval(high),
                          paired_1500_minus_2400_uJ=delta, mean_delta_uJ=mean(delta),
                          nominal_95pct_delta_uJ=interval(delta))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('smoke','campaign'))
    parser.add_argument('--project',type=Path,default=Path.home()/'MLB_EXP006_CPU')
    args = parser.parse_args()
    project = args.project.resolve()
    source, operands = project/'src', project/'operands/canonical'
    model = Path('/proc/device-tree/model').read_text().strip('\0')
    if 'Raspberry Pi 5' not in model:
        raise RuntimeError(f'Expected Raspberry Pi 5, found {model}')
    check_hashes(source,SOURCE_HASHES)
    check_hashes(operands,OPERAND_HASHES)
    check_throttle()
    sys.path.insert(0,str(source))
    from analyze_pi5 import integrate
    from pmic_logger import parse
    rails, _ = parse(command(['vcgencmd','pmic_read_adc']))
    if len(rails)!=12:
        raise RuntimeError(f'Expected 12 matched PMIC rail pairs, found {len(rails)}')
    root = project/'results'
    root.mkdir(exist_ok=True)
    with (root/'.exp006_pi_frequency.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign(root,source,operands,model,rails,integrate,args.phase)


def campaign(root, source, operands, model, rails, integrate, phase):
    smoke = phase=='smoke'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = root/f'exp006_pi_matched_{phase}_{stamp}'
    out.mkdir(parents=True)
    print(f'Output: {out}',flush=True)
    status = 'incomplete'
    try:
        shutil.copyfile(__file__,out/'run_pi_matched.py')
        for name in SOURCE_HASHES:
            shutil.copyfile(source/name,out/name)
        binary = out/'e4_cpu_bench_pi5'
        build = ['g++','-O3','-std=c++17','-mcpu=native',str(source/'e4_cpu_bench_pi5.cpp'),
                 '-o',str(binary),'-lopenblas']
        subprocess.run(build,check=True)
        targets = (2,4) if smoke else TARGETS
        order = ORDER[:1] if smoke else ORDER
        save(out/'manifest.json',dict(model=model,phase=phase,order=order,targets_s=targets,
             pairs=PAIRS,rail_names=sorted(rails),source_hashes=SOURCE_HASHES,
             operand_hashes=OPERAND_HASHES,binary_sha256=sha(binary),build=build,
             compiler=command(['g++','--version']),linked_libraries=command(['ldd',str(binary)]),
             boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
             reference='Per frequency, per operation, interpolated pre and post idle windows',
             common_reference_sensitivity='Constant mean of all four idle anchors within each block and operation',
             max_gap_s=1,min_fraction_active_clock_within_2pct=0.95))
        slopes=[]
        with clocks(out) as process:
            for block, sequence in enumerate(order,1):
                for khz in sequence:
                    folder = out/f'block_{block}_{khz//1000}MHz'
                    folder.mkdir()
                    save(folder/'policy.json',set_clock(process,khz))
                    save(folder/'throttle_before.json',check_throttle())
                    acquire(folder,source,binary,operands,block,khz,smoke)
                    save(folder/'throttle_after.json',check_throttle())
                    slopes.extend(analyze(folder,block,khz,len(rails),targets,integrate))
                    write_csv(out/'block_slopes.csv',slopes)
        status = 'complete_smoke' if smoke else 'complete_campaign'
        summary = dict(status=status,measured_runs=len(slopes)*len(targets))
        if not smoke:
            add_common_reference(slopes)
            write_csv(out/'block_slopes.csv',slopes)
            summary['net_energy']=summarize(slopes, 'net_uJ')
            summary['gross_energy']=summarize(slopes, 'gross_uJ')
            summary['common_reference_sensitivity']=summarize(slopes, 'common_net_uJ')
        save(out/'summary.json',summary)
        print(json.dumps(summary,indent=2),flush=True)
    except BaseException:
        (out/'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        (out/'status.txt').write_text(status+'\n')
        archive = out.with_suffix('.tar.gz')
        with tarfile.open(archive,'w:gz') as tar:
            tar.add(out,arcname=out.name)
        latest = root/f'exp006_pi_matched_{phase}_latest.tar.gz'
        staging = out.with_suffix('.tmp')
        shutil.copyfile(archive,staging)
        staging.replace(latest)
        print(f'Archive: {latest}',flush=True)


if __name__=='__main__':
    main()
