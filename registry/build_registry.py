#!/usr/bin/env python3
"""Build the internal-sensor reference table (registry/reference_table_v1.0.csv).

Every entry is the energy of one reference operation, estimated as the slope of energy against operation
count within a block and summarized over blocks with a two sided 95% t interval. Two kinds of source:

  raw      archives in data/raw. The slopes are re-fitted here from the per-run trials of the accepted
           attempt of every block and checked against the block slopes stored in the archive.
  blocks   block slopes in registry/sources, recomputed from the confirmation archives listed in
           registry/README.md. Those two archives are not in this repository.

Usage: python3 -I registry/build_registry.py          (from the repository root)
Standard library only.
"""
import csv
import hashlib
import io
import json
import math
import statistics as st
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "registry" / "reference_table_v1.0.csv"
VERSION = "1.0"
# Two sided 95% t quantiles keyed by degrees of freedom (kit/common/campaign_io.py keys the same values by block count).
T975 = {1: 12.706204736, 2: 4.302652730, 3: 3.182446305, 4: 2.776445105, 5: 2.570581836, 6: 2.446911851,
        7: 2.364624252, 8: 2.306004135, 9: 2.262157163, 10: 2.228138852, 11: 2.200985160, 12: 2.178812830,
        13: 2.160368656, 14: 2.144786688, 15: 2.131449546, 19: 2.093024054, 23: 2.068657610, 29: 2.045229642}
JETSON = dict(board="Jetson Orin NX", state="10 W mode (nvpmodel 1)", boundary="module input rail VDD_IN, onboard monitor")
PI = dict(board="Raspberry Pi 5", boundary="sum of the 12 PMIC rails (vcgencmd pmic_read_adc)")
CONFIRMATION_ARCHIVES = {
    "jetson": "1ba874cc75b1d66cd0ea36e0a7f3ba834a306ffc314250206dfaf7403bc4e847",
    "pi": "551273374918cded10b6cff19fd2b272b92da1bc4f55df01c556dde2feab2fcc",
}


def t_quantile(df):
    if df in T975:
        return T975[df]
    lower = max(k for k in T975 if k <= df)
    return T975[lower]


def summary(values):
    n = len(values)
    m = st.mean(values)
    h = t_quantile(n - 1) * st.stdev(values) / math.sqrt(n)
    return m, m - h, m + h, n


def welch_sum(a, b):
    """Sum of two means from independent experiments, with a Welch interval."""
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    m = st.mean(a) + st.mean(b)
    h = t_quantile(int(df)) * math.sqrt(va + vb)
    return m, m - h, m + h, f"{len(a)} + {len(b)}"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ols_slope(x, y):
    mx, my = st.mean(x), st.mean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)


def raw_blocks(archive, condition):
    """Per-block slopes (net uJ, gross uJ, us per op) re-fitted from the accepted attempt of each block."""
    out, stored = {}, {}
    with tarfile.open(archive) as tar:
        names = tar.getnames()
        top = names[0].split("/")[0]

        def read(name):
            return tar.extractfile(name).read().decode()
        for r in csv.DictReader(io.StringIO(read(f"{top}/block_slopes.csv"))):
            if r["condition"] == condition:
                stored[int(r["block"])] = float(r["net_uJ"])
        for name in names:
            parts = name.split("/")
            if len(parts) == 3 and parts[1].startswith("block_") and parts[2] == "complete.json":
                block = int(parts[1].split("_")[1])
                attempt = json.loads(read(name))["attempt"]
                runs = [r for r in csv.DictReader(io.StringIO(read(f"{top}/{parts[1]}/{attempt}/trials.csv")))
                        if r["condition"] == condition]
                if len(runs) < 2:
                    continue
                n = [float(r["N"]) for r in runs]
                out[block] = dict(net=ols_slope(n, [float(r["net_J"]) for r in runs]) * 1e6,
                                  gross=ols_slope(n, [float(r["gross_J"]) for r in runs]) * 1e6,
                                  time=ols_slope(n, [float(r["duration_s"]) for r in runs]) * 1e6)
    worst = max(abs(out[b]["net"] - stored[b]) / abs(stored[b]) for b in out)
    if set(out) != set(stored) or worst > 1e-9:
        raise SystemExit(f"{archive}: re-fitted slopes disagree with the archived block slopes ({worst:.2e})")
    return [out[b] for b in sorted(out)]


def source_blocks(path, **match):
    rows = [r for r in csv.DictReader(open(path)) if all(r[k] == v for k, v in match.items())]
    return [dict(net=float(r["net_uJ"]), gross=float(r["gross_uJ"]), time=float(r["time_us"]),
                 block=r["block"]) for r in rows]


def entry(eid, base, operation, implementation, blocks, source, source_ref, paper, note="", state=None):
    net = summary([b["net"] for b in blocks])
    gross = summary([b["gross"] for b in blocks])
    time = st.mean(b["time"] for b in blocks)
    return {"entry_id": eid, "board": base["board"], "operating_state": state or base.get("state", ""),
            "boundary": base["boundary"], "operation": operation, "implementation": implementation,
            "precision": "FP32 strict", "above_idle_uJ": f"{net[0]:#.4g}", "above_idle_ci95_low": f"{net[1]:#.4g}",
            "above_idle_ci95_high": f"{net[2]:#.4g}", "total_uJ": f"{gross[0]:#.4g}",
            "total_ci95_low": f"{gross[1]:#.4g}", "total_ci95_high": f"{gross[2]:#.4g}",
            "time_us_per_op": f"{time:#.4g}", "blocks": net[3], "source_kind": source, "source": source_ref,
            "paper": paper, "note": note}


def pair(eid, base, upd, inf, implementation, source, source_ref, paper, note, same_blocks, state=None):
    def comb(key):
        if same_blocks:
            return summary([u[key] + i[key] for u, i in zip(upd, inf)])
        return welch_sum([u[key] for u in upd], [i[key] for i in inf])
    net, gross = comb("net"), comb("gross")
    time = st.mean(u["time"] for u in upd) + st.mean(i["time"] for i in inf)
    return {"entry_id": eid, "board": base["board"], "operating_state": state or base.get("state", ""),
            "boundary": base["boundary"], "operation": "update + inference", "implementation": implementation,
            "precision": "FP32 strict", "above_idle_uJ": f"{net[0]:#.4g}", "above_idle_ci95_low": f"{net[1]:#.4g}",
            "above_idle_ci95_high": f"{net[2]:#.4g}", "total_uJ": f"{gross[0]:#.4g}",
            "total_ci95_low": f"{gross[1]:#.4g}", "total_ci95_high": f"{gross[2]:#.4g}",
            "time_us_per_op": f"{time:#.4g}", "blocks": net[3], "source_kind": source, "source": source_ref,
            "paper": paper, "note": note}


def main():
    src = ROOT / "registry" / "sources"
    jet_conf = src / "jetson_confirmation_block_slopes.csv"
    pi_conf = src / "pi_confirmation_block_slopes.csv"
    c1 = ROOT / "data/raw/c1_graph_comparison/MLB_C1_jetson_train_results.tar.gz"
    e2 = ROOT / "data/raw/e2_inference_repeatability/MLB_E2_jetson_infer_results.tar.gz"
    jconf_ref = f"{jet_conf.relative_to(ROOT)} (archive sha256 {CONFIRMATION_ARCHIVES['jetson'][:12]})"
    pconf_ref = f"{pi_conf.relative_to(ROOT)} (archive sha256 {CONFIRMATION_ARCHIVES['pi'][:12]})"

    j_cpu = source_blocks(jet_conf, condition="cpu_1t")
    j_gpu = source_blocks(jet_conf, condition="gpu")
    j_inf = raw_blocks(e2, "ref_cpu")
    c1_cpu, c1_cub, c1_tg = (raw_blocks(c1, c) for c in ("ref_cpu", "ref_gpu", "torch_graph"))
    rows = [
        entry("J-U-CPU", JETSON, "update", "CPU, OpenBLAS, 1 thread (archived E4 executable)", j_cpu, "blocks", jconf_ref,
              "Table III"),
        entry("J-U-GPU-CUBLAS", JETSON, "update", "GPU, cuBLAS, 8 updates per CUDA Graph (archived E3 executable)", j_gpu,
              "blocks", jconf_ref, "Table III"),
        entry("J-I-CPU", JETSON, "inference", "CPU, OpenBLAS, 4 threads pinned to cores 0 to 3", j_inf, "raw",
              str(e2.relative_to(ROOT)), "Table III"),
        pair("J-P-CPU", JETSON, j_cpu, j_inf, "J-U-CPU + J-I-CPU", "blocks + raw", f"{jconf_ref}; {e2.relative_to(ROOT)}",
             "Table III", "Update and inference from separate experiments, Welch interval", same_blocks=False),
        entry("J-U-CPU-C1", JETSON, "update", "CPU, OpenBLAS, 1 thread, in the C1 comparison", c1_cpu, "raw",
              str(c1.relative_to(ROOT)), "Section V-A", "Same executable as J-U-CPU, 16 later blocks"),
        entry("J-U-GPU-CUBLAS-C1", JETSON, "update", "GPU, cuBLAS graph, in the C1 comparison", c1_cub, "raw",
              str(c1.relative_to(ROOT)), "Table III"),
        entry("J-U-GPU-TORCHGRAPH-C1", JETSON, "update", "GPU, PyTorch CUDA Graph, 8 updates per graph", c1_tg, "raw",
              str(c1.relative_to(ROOT)), "Table III"),
    ]
    for khz, label in (("1500000", "1.5"), ("2400000", "2.4")):
        upd = source_blocks(pi_conf, frequency_kHz=khz, operation="train")
        inf = source_blocks(pi_conf, frequency_kHz=khz, operation="infer")
        state = f"CPU fixed at {label} GHz, performance governor"
        impl = "CPU, OpenBLAS, 1 pinned thread (archived Pi executable)"
        rows += [entry(f"P-U-{label}", PI, "update", impl, upd, "blocks", pconf_ref, "Table III", state=state),
                 entry(f"P-I-{label}", PI, "inference", impl, inf, "blocks", pconf_ref, "Table III", state=state),
                 pair(f"P-P-{label}", PI, upd, inf, f"P-U-{label} + P-I-{label}", "blocks", pconf_ref, "Table III",
                      "Update and inference measured in the same blocks, paired interval", same_blocks=True, state=state)]
    for r in rows:
        r["registry_version"] = VERSION
    fields = ["registry_version", "entry_id", "board", "operating_state", "boundary", "operation", "implementation",
              "precision", "above_idle_uJ", "above_idle_ci95_low", "above_idle_ci95_high", "total_uJ", "total_ci95_low",
              "total_ci95_high", "time_us_per_op", "blocks", "source_kind", "source", "paper", "note"]
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rows)} entries)")
    print(f"{'entry':24s} {'above idle uJ':>28s} {'total uJ':>10s} {'us/op':>8s} blocks")
    for r in rows:
        print(f"{r['entry_id']:24s} {r['above_idle_uJ']:>9s} [{r['above_idle_ci95_low']}, {r['above_idle_ci95_high']}]"
              f"{r['total_uJ']:>12s} {r['time_us_per_op']:>8s}  {r['blocks']}")
    print("sources:", {p.name: sha(p)[:12] for p in (jet_conf, pi_conf)})


if __name__ == "__main__":
    sys.exit(main())
