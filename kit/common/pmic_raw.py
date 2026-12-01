#!/usr/bin/env python3
"""Raspberry Pi 5 internal power logger (PMIC rails).

Each sample runs `vcgencmd pmic_read_adc`, pairs every <RAIL>_A current with its <RAIL>_V voltage,
and records the sum of V x I over all rails: the power delivered through the PMIC rails (internal
boundary; it excludes the 5 V input path, USB peripherals and regulator losses). Input voltage
(EXT5V_V), the CPU core rail, SoC temperature, CPU frequency and fan speed are logged alongside.

Timestamps: CLOCK_MONOTONIC (same clock as the benchmark markers) and CLOCK_REALTIME, both taken
at the midpoint of the vcgencmd call.

--fake produces the same text format from /proc/stat CPU load, for testing off the Pi.
"""
import argparse, csv, glob, re, signal, subprocess, sys, time, random, json

LINE = re.compile(r'^\s*(\S+)\s+(current|volt)\(\d+\)=([-\d.eE+]+)([AV])\s*$')
RUN = True


def stop(*_):
    global RUN
    RUN = False


def parse(text):
    cur, volt = {}, {}
    for ln in text.splitlines():
        m = LINE.match(ln)
        if not m:
            continue
        name, kind, val, _ = m.groups()
        base = name.rsplit('_', 1)[0]
        (cur if kind == 'current' else volt)[base] = float(val)
    rails = {k: cur[k] * volt[k] for k in cur if k in volt}
    return rails, volt.get('EXT5V', float('nan'))


def read_file(p, scale=1.0):
    try:
        return float(open(p).read().strip()) * scale
    except Exception:
        return float('nan')


_prev = None
def fake_text():
    """Synthetic pmic_read_adc output driven by real CPU load (testing only)."""
    global _prev
    v = list(map(int, open('/proc/stat').readline().split()[1:]))
    idle, tot = v[3] + v[4], sum(v)
    busy = 0.0
    if _prev:
        d_t, d_i = tot - _prev[1], idle - _prev[0]
        busy = 0.0 if d_t <= 0 else 1 - d_i / d_t
    _prev = (idle, tot)
    core_a = 0.9 + 3.2 * busy + random.gauss(0, 0.02)
    return (f"     VDD_CORE_A current(7)={core_a:.8f}A\n       3V3_SYS_A current(1)=0.05269640A\n"
            f"      1V8_SYS_A current(2)=0.18786400A\n     VDD_CORE_V volt(15)=0.80000000V\n"
            f"       3V3_SYS_V volt(9)=3.30156000V\n      1V8_SYS_V volt(10)=1.80000000V\n"
            f"        EXT5V_V volt(24)=5.15112000V\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--interval-ms', type=float, default=100.0)
    ap.add_argument('--raw-out', required=True)
    ap.add_argument('--fake', action='store_true')
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    fan = (glob.glob('/sys/devices/platform/cooling_fan/hwmon/hwmon*/fan1_input') or [''])[0]
    with open(a.out, 'w', newline='') as f, open(a.raw_out, 'w') as raw:
        w = csv.writer(f)
        w.writerow(['mono_ns', 'realtime_ns', 'power_W', 'vdd_core_W', 'ext5v_V', 'temp_C', 'cpu0_freq_MHz', 'fan_rpm', 'n_rails'])
        nxt = time.monotonic()
        while RUN:
            m0, r0 = time.monotonic_ns(), time.time_ns()
            if a.fake:
                text = fake_text()
            else:
                text = subprocess.run(['vcgencmd', 'pmic_read_adc'], capture_output=True, text=True).stdout
            m1, r1 = time.monotonic_ns(), time.time_ns()
            raw.write(json.dumps({'mono_ns': (m0+m1)//2, 'vcgencmd': text})+'\n')
            raw.flush()
            rails, ext5v = parse(text)
            if rails:
                w.writerow([(m0 + m1) // 2, (r0 + r1) // 2, f"{sum(rails.values()):.6f}", f"{rails.get('VDD_CORE', float('nan')):.6f}",
                            f"{ext5v:.5f}", f"{read_file('/sys/class/thermal/thermal_zone0/temp', 1e-3):.2f}",
                            f"{read_file('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq', 1e-3):.0f}",
                            f"{read_file(fan) if fan else float('nan'):.0f}", len(rails)])
                f.flush()
            nxt += a.interval_ms / 1000.0
            time.sleep(max(0.0, nxt - time.monotonic()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
