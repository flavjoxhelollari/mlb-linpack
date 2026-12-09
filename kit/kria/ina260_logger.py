#!/usr/bin/env python3
"""Kria KV260 power logger (INA260 at U14, read through the Linux IIO driver).

Every sample reads the INA260 power register (10 mW per step). The device converts
every 8.8 ms (1.1 ms voltage, 1.1 ms current, 4 averages), so a 5 ms poll sees every
conversion at least once. Current, voltage, CPU frequency, the three AMS temperatures
and the fan PWM are refreshed every AUX_EVERY samples and carried between refreshes.

Timestamps: CLOCK_MONOTONIC (the clock of the benchmark markers) and CLOCK_REALTIME,
both at the midpoint of the power register read. Stops on SIGINT or SIGTERM.

--fake replaces the sensor with a value driven by /proc/stat CPU load, for testing off
the board. No sudo is needed.
"""
import argparse
import csv
import glob
import os
import random
import signal
import sys
import time

IIO = '/sys/bus/iio/devices'
RUN = True
AUX_EVERY = 20


def stop(*_):
    global RUN
    RUN = False


def find_ina260():
    for d in sorted(glob.glob(f'{IIO}/iio:device*')):
        try:
            if open(f'{d}/name').read().strip() == 'ina260':
                return d
        except OSError:
            pass
    raise RuntimeError('INA260 IIO device not found')


def find_hwmon(name):
    for h in sorted(glob.glob('/sys/class/hwmon/hwmon*')):
        try:
            if open(f'{h}/name').read().strip() == name:
                return h
        except OSError:
            pass
    return None


class Attr:
    def __init__(self, path):
        self.fd = os.open(path, os.O_RDONLY) if path and os.path.exists(path) else None

    def read(self):
        if self.fd is None:
            return float('nan')
        try:
            return float(os.pread(self.fd, 64, 0))
        except (OSError, ValueError):
            return float('nan')


class FakeConst:
    def __init__(self, value):
        self.value = value

    def read(self):
        return self.value


class FakeSensor:
    def __init__(self):
        self.prev = None
        self.busy = 0.0

    def read(self):
        v = list(map(int, open('/proc/stat').readline().split()[1:]))
        idle, tot = v[3] + v[4], sum(v)
        if self.prev and tot > self.prev[1]:
            self.busy = 1 - (idle - self.prev[0]) / (tot - self.prev[1])
        self.prev = (idle, tot)
        return round((4.91 + 1.2 * self.busy + random.gauss(0, 0.02)) * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--interval-ms', type=float, default=5.0)
    ap.add_argument('--fake', action='store_true')
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    if a.fake:
        power, pscale = FakeSensor(), 10.0
        cur = volt = Attr(None)
        cscale = vscale = 1.25
    else:
        d = find_ina260()
        pscale = float(open(f'{d}/in_power2_scale').read())      # mW per LSB
        cscale = float(open(f'{d}/in_current0_scale').read())    # mA per LSB
        vscale = float(open(f'{d}/in_voltage1_scale').read())    # mV per LSB
        power = Attr(f'{d}/in_power2_raw')
        cur, volt = Attr(f'{d}/in_current0_raw'), Attr(f'{d}/in_voltage1_raw')
    ams, fan = find_hwmon('ams'), find_hwmon('pwmfan')
    temps = [Attr(f'{ams}/temp{i}_input' if ams else None) for i in (1, 2, 3)]
    pwm = Attr(f'{fan}/pwm1' if fan else None)
    freq = Attr('/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq')
    if a.fake:  # test only: frequency from the fake helper, fixed temperatures
        freq = Attr(os.environ.get('MLB_KRIA_FAKE_FREQ'))
        temps = [FakeConst(40000.0)] * 3

    period = a.interval_ms / 1000.0
    aux = [float('nan')] * 7
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['mono_ns', 'realtime_ns', 'power_W', 'current_A', 'voltage_V',
                    'cpu0_freq_MHz', 'temp1_C', 'temp2_C', 'temp3_C', 'fan_pwm'])
        nxt, k = time.monotonic(), 0
        while RUN:
            m0, r0 = time.monotonic_ns(), time.time_ns()
            raw = power.read()
            m1, r1 = time.monotonic_ns(), time.time_ns()
            if k % AUX_EVERY == 0:
                aux = [cur.read() * cscale / 1e3, volt.read() * vscale / 1e3, freq.read() / 1e3,
                       *(t.read() / 1e3 for t in temps), pwm.read()]
            w.writerow([(m0 + m1) // 2, (r0 + r1) // 2, f'{raw * pscale / 1e3:.3f}',
                        f'{aux[0]:.5f}', f'{aux[1]:.5f}', f'{aux[2]:.0f}',
                        f'{aux[3]:.2f}', f'{aux[4]:.2f}', f'{aux[5]:.2f}', f'{aux[6]:.0f}'])
            k += 1
            if k % 200 == 0:
                f.flush()
            nxt += period
            delay = nxt - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -1.0:
                nxt = time.monotonic()
        f.flush()
    return 0


if __name__ == '__main__':
    sys.exit(main())
