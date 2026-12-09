#!/usr/bin/env python3
"""MLB-Linpack campaign on the Raspberry Pi 5: same design as the Jetson confirmation campaign (E9).

For each configuration (implementation, threads, cores) and each operation (train, infer):
  for each of --blocks blocks:
    settle idle, reference window (pre)
    the run lengths in random order (fixed seed); each run warms up, then is measured
    settle idle, reference window (post)
Every run's outputs are checked against FP64 before its energy can be used.
The power logger runs for the whole campaign; this script only writes markers.
"""
import argparse, csv, json, os, random, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_outputs as V



def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:
        return f"unavailable ({e})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--bin', required=True); ap.add_argument('--operands', required=True)
    ap.add_argument('--configs', default='openblas:4:0-3,manual:1:0', help='impl:threads:cpus, comma separated')
    ap.add_argument('--ops', default='train,infer')
    ap.add_argument('--targets', default='4,8,12,20'); ap.add_argument('--blocks', type=int, default=3)
    ap.add_argument('--warmup', type=float, default=20.0); ap.add_argument('--settle', type=float, default=30.0)
    ap.add_argument('--ref', type=float, default=60.0); ap.add_argument('--gap', type=float, default=3.0)
    ap.add_argument('--seed', type=int, default=20261019)
    ap.add_argument('--shape', default='exp006', help='label used in configuration names (exp006 keeps plain names)')
    ap.add_argument('--pairs', default='', help='impl:threads:cpus@op,... (overrides --configs x --ops; for confirmation)')
    a = ap.parse_args()
    out = Path(a.out); (out / 'runs').mkdir(parents=True, exist_ok=True)
    ops = V.load(a.operands)
    FLOPS = ops['flops']
    if a.pairs:
        work = [(tuple(x.split('@')[0].split(':')), x.split('@')[1]) for x in a.pairs.split(',')]
    else:
        work = [(tuple(c.split(':')), op) for c in a.configs.split(',') for op in a.ops.split(',')]
    targets = [float(t) for t in a.targets.split(',')]
    rng = random.Random(a.seed)

    mk = open(out / 'markers.csv', 'w', newline=''); mw = csv.writer(mk)
    mw.writerow(['kind', 'config', 'op', 'block', 'label', 'run_id', 'target_s', 'N', 'flops_per_op',
                 'start_mono_ns', 'end_mono_ns', 'start_realtime_ns', 'end_realtime_ns', 'valid', 'check_ratio', 'final_check', 'shape'])
    st = open(out / 'state_log.txt', 'w')
    plan = []

    def state(tag):
        st.write(f"== {tag}  {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
        for c in ('vcgencmd get_throttled', 'vcgencmd measure_temp', 'vcgencmd measure_clock arm',
                  'cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor',
                  'cat /sys/class/thermal/cooling_device0/cur_state 2>/dev/null'):
            st.write(f"{c}: {sh(c)}\n")
        st.flush()

    def ref(cfg, op, b, label):
        time.sleep(a.settle)
        m0, r0 = time.monotonic_ns(), time.time_ns()
        time.sleep(a.ref)
        m1, r1 = time.monotonic_ns(), time.time_ns()
        mw.writerow(['ref', cfg, op, b, label, f"{cfg}_{op}_b{b}_{label}", '', '', '', m0, m1, r0, r1, '', '', '', a.shape]); mk.flush()
        print(f"  REF {label}: {a.ref:.0f} s", flush=True)

    state('campaign start')
    for (impl, thr, cpus), op in work:
        cfg = f"{impl}_t{thr}" if a.shape == 'exp006' else f"{a.shape}_{impl}_t{thr}"
        if True:
            for b in range(1, a.blocks + 1):
                order = targets[:]; rng.shuffle(order)
                plan.append(dict(config=cfg, op=op, block=b, order=order))
                print(f"\n=== {cfg} {op} block {b}: order {order}", flush=True)
                state(f"{cfg} {op} block {b} start")
                ref(cfg, op, b, 'pre')
                for T in order:
                    rid = f"{cfg}_{op}_b{b}_T{T:g}s"
                    p = out / 'runs' / rid
                    cmd = ['taskset', '-c', cpus, a.bin, '--mode', op, '--impl', impl, '--threads', thr,
                           '--target-seconds', str(T), '--warmup-seconds', str(a.warmup), '--operands', a.operands,
                           '--run-id', rid, '--marker-out', f"{p}_marker.csv", '--output-out', f"{p}_output.f32le.bin"]
                    if op == 'train':
                        cmd += ['--w1-out', f"{p}_W1.f32le.bin"]
                    env = dict(os.environ, OPENBLAS_NUM_THREADS=thr, OMP_NUM_THREADS=thr)
                    with open(f"{p}.log", 'w') as lg:
                        rc = subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT, env=env).returncode
                    if rc != 0:
                        print(f"  RUN FAILED rc={rc}: {rid} (see {p}.log)", flush=True); sys.exit(rc)
                    m = next(csv.DictReader(open(f"{p}_marker.csv")))
                    chk = (V.check_train(ops, f"{p}_W1.f32le.bin", f"{p}_output.f32le.bin") if op == 'train'
                           else V.check_infer(ops, f"{p}_output.f32le.bin"))
                    mw.writerow(['run', cfg, op, b, f"T{T:g}s", rid, T, m['logical_ops'], FLOPS[op],
                                 m['start_mono_ns'], m['end_mono_ns'], m['start_realtime_ns'], m['end_realtime_ns'],
                                 int(chk['valid']), f"{chk['step_max_err_over_bound']:.4g}", f"{chk['final_rel_to_Wstar']:.3g}", a.shape]); mk.flush()
                    dur = (int(m['end_mono_ns']) - int(m['start_mono_ns'])) / 1e9
                    print(f"  RUN {rid}: N={m['logical_ops']} {dur:.2f} s  valid={chk['valid']}", flush=True)
                    if not chk['valid']:
                        print("  VALIDITY FAIL: this run's energy will be excluded", flush=True)
                    time.sleep(a.gap)
                ref(cfg, op, b, 'post')
                state(f"{cfg} {op} block {b} end")
    json.dump(dict(vars(a), plan=plan), open(out / 'campaign_plan.json', 'w'), indent=1)
    state('campaign end')
    print("\nCAMPAIGN DONE", flush=True)


if __name__ == '__main__':
    main()
