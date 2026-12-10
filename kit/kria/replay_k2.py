#!/usr/bin/env python3
"""Recompute the Kria K2 result from its archive, with no board.

    python3 kit/kria/replay_k2.py data/raw/k1_kria/k1r_kria_campaign_20261203T034139Z_incomplete.tar.gz

K2 repeated the K1 protocol on the same boot and stopped in block 8, whose 0.67 GHz run failed, so the board
wrote no summary.json. This script extracts the archive into a temporary folder, checks the archived runner
against the hash in its manifest, reruns that runner's own analysis on the raw INA260 telemetry and run
markers, keeps the blocks complete at both clocks, prints the paired difference of each block and the mean
with a t interval on n - 1 degrees of freedom, and checks that the runner's own summary gives the same
values. It also checks the recomputed slopes against block_slopes.csv written on the board.
Needs Python 3.10 or newer and numpy.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import tarfile
import tempfile

T975 = {4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646}
LOW, HIGH = 666666, 1333333


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
        if sha(root / 'run_kria.py') != manifest['runner_sha256']:
            sys.exit('archived runner does not match its manifest hash')
        spec = importlib.util.spec_from_file_location('run_kria_archived', root / 'run_kria.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)

        slopes, skipped = [], []
        for block, sequence in enumerate(manifest['order'], 1):
            for khz in sequence:
                folder = root / f'block_{block}_{khz // 1000}MHz'
                try:
                    slopes.extend(runner.analyze(folder, block, khz, tuple(manifest['targets_s'])))
                except RuntimeError:
                    skipped.append(folder.name)
        runner.add_common_reference(slopes)
        clocks = {}
        for s in slopes:
            clocks.setdefault(s['block'], set()).add(s['frequency_kHz'])
        blocks = sorted(b for b, c in clocks.items() if c == {LOW, HIGH})
        slopes = [s for s in slopes if s['block'] in blocks]

        board = {(int(r['block']), int(r['frequency_kHz']), r['operation']): r
                 for r in csv.DictReader(open(root / 'block_slopes.csv'))}
        board_ok = all(abs(float(board[(s['block'], s['frequency_kHz'], s['operation'])][k]) - s[k])
                       <= 1e-9 * max(1.0, abs(s[k])) for s in slopes for k in ('gross_uJ', 'net_uJ'))

        print(f"Runner hash matches manifest: {manifest['runner_sha256'][:12]}")
        print(f"Skipped (failed run): {', '.join(skipped) or 'none'}")
        print(f"Blocks complete at both clocks: {len(blocks)} ({', '.join(map(str, blocks))})")
        print("Update + inference, 0.67 minus 1.33 GHz, per block difference in uJ")
        same = board_ok
        for key, label in (('gross_uJ', 'total'), ('net_uJ', 'above idle')):
            diffs = []
            for b in blocks:
                per = {LOW: 0.0, HIGH: 0.0}
                for s in slopes:
                    if s['block'] == b:
                        per[s['frequency_kHz']] += s[key]
                diffs.append(per[LOW] - per[HIGH])
            n = len(diffs)
            mean = statistics.fmean(diffs)
            half = T975[n - 1] * statistics.stdev(diffs) / n ** 0.5
            print(f"  {label}: {', '.join(f'{d:+.2f}' for d in diffs)}")
            print(f"    mean {mean:+.2f} uJ [{mean - half:+.2f}, {mean + half:+.2f}], {n - 1} degrees of freedom")
            ref = runner.summarize(slopes, key)['sum']
            lo, hi = ref['ci95_delta']
            same &= abs(ref['mean_delta'] - mean) < 1e-9 and abs(lo - (mean - half)) < 1e-3 and abs(hi - (mean + half)) < 1e-3
        print("Matches block_slopes.csv and the runner's own summary: " + ('yes' if same else 'NO'))
        sys.exit(0 if same else 1)


if __name__ == '__main__':
    main()
