"""Reintegrate relative VDD_IN traces and reproduce the accepted Nano block metrics."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.stats import t

BASE = Path(__file__).resolve().parent
SRC = BASE / "data"
OUT = BASE / "output"
FIELDS = ("net_J", "total_J", "seconds")
DEVICES = ("cpu", "gpu")


def require(condition, name):
    if not condition:
        raise ValueError(name)


def fit(rows, key):
    x = np.array([r["n"] for r in rows])
    y = np.array([r[key] for r in rows])
    require(len(set(x)) == len(x) >= 2, "counts")
    dx = x - x.mean()
    slope = float(dx @ (y - y.mean()) / (dx @ dx))
    return slope, y.mean() - slope * x.mean()


def integrate(meta, arrays, name):
    mw = arrays[name+"_mW"]
    ns = np.r_[0, arrays[name+"_dt"].cumsum(dtype=np.int64)] + meta["first"]
    power = mw / 1000
    gap = 250000000 if name.startswith("sq") else 300000000
    require(len(mw) == len(ns) and 0 < np.diff(ns).min()
            and np.diff(ns).max() <= gap, name + " gap")

    def area(a, b):
        require(ns[0] <= a < b <= ns[-1], name + " coverage")
        grid = np.r_[a, ns[(ns > a) & (ns < b)], b]
        return trapezoid(np.interp(grid, ns, power), (grid-a) * 1e-9)

    def samples(a, b):
        return int(ns.searchsorted(b, "right") - ns.searchsorted(a, "right"))

    idle = [area(e-60_000_000_000, e)/60 for e in (0, meta["end"])]
    times = np.array([0, meta["end"]]) - 30_000_000_000
    require(abs(idle[0]-idle[1]) <= .10, name + " drift")
    for w in meta["windows"]:
        require(w.get("service", True), name + " service")
        for prefix, start, finish in [("", "a", "b"), ("process_", "launch", "exit")]:
            if start not in w:
                continue
            a, b = w[start], w[finish]
            require(times[0] < a < b < times[1], name + " anchors")
            energy = area(a, b)
            duration = (b-a)*1e-9
            p = np.interp((a+b)/2, times, idle)
            w[prefix+"seconds"] = duration
            w[prefix+"idle_W"] = p
            w[prefix+"total_J"] = energy
            w[prefix+"net_J"] = energy - p*duration
            w[prefix+"samples"] = samples(a, b)
        if "active" in w:
            require(len(w["active"]) == w["n"], "period count")
            w["active_s"] = mean((b-a)/1e9 for a,b in w["active"])
            w["active_J_diagnostic"] = mean(area(a,b) for a,b in w["active"])
            w["min_active_samples"] = min(samples(a,b) for a,b in w["active"])
    return len(mw)


def block(rows):
    groups = defaultdict(list)
    for w in rows:
        groups[w["label"]].append(w)
    values = {}
    for label, part in groups.items():
        rr = sorted(part, key=lambda w:w["n"])
        key = label + "/"
        kind = rr[0]["kind"]
        if kind == "slope":
            require(len(rr) == 4, key)
            for f in FIELDS:
                values[key+f+"_per_op"] = fit(rr, f)[0]
            values[key+"min_samples"] = min(w["samples"] for w in rr)
        elif kind == "request":
            w, = rr
            for f in FIELDS[:2]:
                values[key+f+"_period"] = w[f]/w["n"]
            for f in ("active_s", "min_active_samples", "active_J_diagnostic"):
                values[key+f] = w[f]
        elif kind == "application":
            for f in FIELDS:
                values[key+f+"_process"] = rr[0]["process_"+f]
                if len(rr) == 3:
                    _, lo, hi = rr
                    values[key+f+"_pass"] = (hi[f]-lo[f])/(hi["n"]-lo["n"])
                else:
                    w, = rr
                    values[key+f+"_per_unit"] = w[f]/w["units"]
        elif kind == "detector":
            for f in FIELDS:
                beta, intercept = fit(rr, "process_"+f)
                values[key+f+"_image"] = beta
                if len(rr) == 3:
                    values[key+f+"_intercept"] = intercept
            if label.endswith("task"):
                values[key+"idle_W"] = mean(w["process_idle_W"] for w in rr)
        elif kind == "square":
            key = label.split("_")[0]+"/"
            for w in rr:
                for f in ("process_total_J","process_net_J","process_seconds","total_J","seconds"):
                    if f in w:
                        values[key+str(w["n"])+"/"+f] = w[f]
            if len(rr) == 4:
                for f in ("total_J", "process_total_J", "process_seconds"):
                    values[key+f+"_slope"], values[key+f+"_intercept"] = fit(rr, f)
        else:
            raise ValueError(kind)
    for a,b in [("cpu1.train","q8.train"), ("cpu1.train","torch_graph.train"),
                ("q2.train","q64.train"), ("cpu1.infer","cpu4.infer")]:
        if a in groups and b in groups:
            for f in FIELDS:
                suffix = "/"+f+"_per_op"
                values[a+"-minus-"+b+suffix] = values[a+suffix] - values[b+suffix]
    for dev in ("cpu","cuda"):
        if dev+".loader" in groups:
            values[dev+"/batch_saving_pct"] = 100*(1-values[dev+".sliced/net_J_per_unit"]
                                                   / values[dev+".loader/net_J_per_unit"])
    return values


def square_choices(calibration):
    # Fit using only the three calibration blocks. No test costs enter the choices.
    predictions = defaultdict(dict)
    for dev in DEVICES:
        def avg(key):
            return mean(x[dev+"/"+key] for x in calibration)
        outside = [v-x[k.replace("process_","")] for x in calibration for k,v in x.items()
                   if k.startswith(dev+"/") and k.endswith("/process_total_J")]
        require(len(outside) == 12, "square processes")
        slope = avg("total_J_slope")
        for n in (96000, 240000, 384000):
            for rule, start in [("mean",mean(outside)), ("median",median(outside)),
                                ("loop",avg("total_J_intercept"))]:
                predictions[rule,n][dev] = start+n*slope
            for rule, f in [("affine","process_total_J"), ("time","process_seconds")]:
                predictions[rule,n][dev] = avg(f+"_intercept")+n*avg(f+"_slope")
    return {(r,n): "cpu" if v["cpu"]<v["gpu"] else "gpu" for (r,n),v in predictions.items()}


def detector(calibration):
    rows = []
    for count in (1,2,4,8,16,64,256):
        pred = {}
        for path in ("cpu1","cpu4","gpu"):
            for quantity in ("total_J","seconds"):
                key = path+".task/"+quantity
                pred[path+"_"+quantity] = mean(v[key+"_intercept"] + count*v[key+"_image"]
                                                 for v in calibration)
        for quantity in ("total_J","seconds"):
            choice = min(("cpu1","cpu4","gpu"), key=lambda d:pred[d+"_"+quantity])
            require(choice == "gpu", "S1 design changed")
            pred["choice_"+quantity] = choice
        rows.append(dict(images=count, **pred))
    pd.DataFrame(rows).to_csv(OUT/"nano_s1_forecasts.csv",index=False)


def main():
    OUT.mkdir(exist_ok=True)
    records = json.loads((SRC/"nano_windows.json").read_text())
    expected = json.loads((SRC/"nano_expected.json").read_text())
    require(len(records)==133 and len(expected)==21, "study inventory")
    metrics, inventory, measured = [], [], {}
    for study, blocks in sorted(expected.items()):
        nwin = npoints = 0
        measured[study] = []
        if study == "sqtest":
            choices = square_choices(measured["sqfit"])
        with np.load(SRC/f"nano_{study}.npz", allow_pickle=False) as traces:
            for i, reference in enumerate(blocks, 1):
                ident = f"{study}_{i}"
                meta = records.pop(ident)
                npoints += integrate(meta,traces,ident)
                nwin += len(meta["windows"])
                values = block(meta["windows"])
                if study == "sqtest":
                    for rule in ("mean","median","loop","affine","time","cpu","gpu"):
                        values[rule+"/cost_J"] = sum(
                            values[f"{choices.get((rule,n),rule)}/{n}/process_total_J"]
                            for n in (96000,240000,384000))
                    for k in list(values):
                        if k.endswith("/cost_J"):
                            values[k.replace("cost_J","vs_gpu_J")] = values[k]-values["gpu/cost_J"]
                require(values.keys()==reference.keys(), ident+" metric names")
                keys = sorted(values)
                np.testing.assert_allclose([values[k] for k in keys],[reference[k] for k in keys],
                                           rtol=2e-8,atol=2e-12,err_msg=ident)
                metrics.extend((study,i,k,values[k]) for k in keys)
                measured[study].append(values)
        inventory.append((study,len(blocks),nwin,npoints))
    require(not records and sum(row[2] for row in inventory)==1744, "window inventory")
    detector(measured["s1"])
    frame = pd.DataFrame(metrics,columns=["study","block","metric","value"])
    # Verify that the paired component and precision tables use these same observations.
    table = frame.set_index(["study","block","metric"]).value
    cc = pd.read_csv(SRC/"components.csv").set_index(["study","block","metric"]).value
    np.testing.assert_allclose(table.loc[cc.index],cc,rtol=2e-8,atol=2e-12)
    for r in pd.read_csv(SRC/"consecutive.csv").query("board == 'Nano'").itertuples():
        for f in ("net_J_image","total_J_image","idle_W"):
            if pd.notna(getattr(r,f)):
                np.testing.assert_allclose(table["t4",r.block,r.precision+"."+r.scope+"/"+f],
                                           getattr(r,f),rtol=2e-8,atol=2e-12)
    frame.to_csv(OUT/"nano_blocks.csv",index=False)
    stats = frame.groupby(["study","metric"]).value.agg(["count","mean","sem"]).reset_index()
    half = t.ppf(.975,stats["count"]-1)*stats.pop("sem")
    stats["lo"], stats["hi"] = stats["mean"]-half, stats["mean"]+half
    stats.to_csv(OUT/"nano_summary.csv",index=False)
    inv = pd.DataFrame(inventory,columns=["study","blocks","windows","samples"])
    inv.to_csv(OUT/"nano_inventory.csv",index=False)
    print(f"Nano: {len(inv)} studies, {inv.blocks.sum()} blocks, {inv.windows.sum()} windows, "
          f"{inv.samples.sum()} power readings, {len(frame)} verified metrics. S1 fixed_only.")


if __name__ == "__main__":
    main()
