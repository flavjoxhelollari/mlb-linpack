#!/usr/bin/env python3
"""Recompute the Kria K1 result from its archive, with no board.

    python3 kit/kria/replay_k1.py data/raw/k1_kria/k1_kria_campaign_20261202T233731Z.tar.gz

Extracts the archive into a temporary folder, checks the archived runner against the hash in its manifest,
then reruns that runner's own analysis (integration, idle interpolation, slopes, intervals) on the raw
INA260 telemetry and run markers of all 16 accepted blocks. Prints the headline numbers and whether they
match the summary.json written on the board. Needs Python 3.10 or newer and numpy.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
import tempfile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b, tol=1e-9):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return abs(a - b) <= tol * max(1.0, abs(b))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('archive')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(args.archive) as tar:
            try:
                tar.extractall(tmp, filter='data')
            except TypeError:  # Python before 3.10.12 has no extraction filter
                tar.extractall(tmp)
        (root,) = Path(tmp).iterdir()
        manifest = json.loads((root / 'manifest.json').read_text())
        archived = json.loads((root / 'summary.json').read_text())
        if sha(root / 'run_kria.py') != manifest['runner_sha256']:
            sys.exit('archived runner does not match its manifest hash')
        spec = importlib.util.spec_from_file_location('run_kria_archived', root / 'run_kria.py')
        k1 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(k1)

        slopes = []
        for block, sequence in enumerate(manifest['order'], 1):
            for khz in sequence:
                folder = root / f'block_{block}_{khz // 1000}MHz'
                slopes.extend(k1.analyze(folder, block, khz, tuple(manifest['targets_s'])))
        k1.add_common_reference(slopes)
        total = k1.summarize(slopes, 'gross_uJ')
        above = k1.summarize(slopes, 'net_uJ')

    def fmt(s):
        lo, hi = s['ci95_delta']
        return f"{s['mean_delta']:+.1f} uJ [{lo:+.1f}, {hi:+.1f}]"

    print(f"Runner hash matches manifest: {manifest['runner_sha256'][:12]}")
    print(f"Blocks accepted: {len({s['block'] for s in slopes})} per clock, {len(slopes) * 4} runs")
    print("Update + inference, 0.67 minus 1.33 GHz")
    print(f"  total: {fmt(total['sum'])}")
    print(f"  above idle: {fmt(above['sum'])}")
    same = close(total, archived['gross_energy_uJ']) and close(above, archived['net_energy_uJ'])
    print("Matches the board's summary.json: " + ('yes' if same else 'NO'))
    sys.exit(0 if same else 1)


if __name__ == '__main__':
    main()
