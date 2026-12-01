"""Block-level N1, N3 and E2 summaries. Energies are in microjoules."""
import math
from campaign_io import json_write, stats

KEYS = ("net_uJ", "gross_uJ")


def paired(a,b):
    result = {"difference": stats(x-y for x,y in zip(a,b))}
    if min(a+b) > 0:
        logs = stats(math.log(x/y) for x,y in zip(a,b))
        result["geometric_paired_ratio"] = {
            "mean": math.exp(logs["mean"]), "nominal_95_interval":
            [math.exp(x) for x in logs["nominal_95_interval"]]}
    else:
        result["ratio_note"] = "At least one slope is nonpositive; report the signed difference."
    return result


def resolved_lower(contrast):
    return contrast["difference"]["nominal_95_interval"][1] < 0


def n1(a, data):
    primary = "torch_cuda" if a.device == "jetson" else "torch_cpu"
    results = {}
    for key in KEYS:
        declared = "ref_gpu" if a.device == "jetson" and a.operation == "train" and key == "gross_uJ" else "ref_cpu"
        ref = data[declared][key]
        system = data[primary][key]
        budget = paired(system,ref)
        budget["target_uJ"] = {str(f): stats(r+f*(s-r) for r,s in zip(ref,system)) for f in (.90,.75,.50)}
        gap = {row: paired(entry[key],ref) for row,entry in data.items() if row != declared}
        results[key] = {"declared_reference":declared, "primary_pytorch_eager":primary,
                        "primary_gap":budget, "all_rows_vs_reference":gap,
                        "search_gap_rows": [row for row,res in gap.items() if not row.startswith("full_")
                                            and not row.startswith("ref_") and resolved_lower(res)],
                        "model_rows": [row for row in gap if row.startswith("full_")]}
    return results


def n3(data):
    FLOPS = 599168
    LOGICAL_BYTES = 212224
    result = {"cpu":{}, "gpu":{}}
    for key in KEYS:
        cpu, gpu = [], []
        for i in range(len(data["ref_cpu"][key])):
            def val(name, field=key):
                return data[name][field][i]
            b = val("fma_var")
            spin_power = val("spin")/val("spin","time_us") if val("spin","time_us") > 0 else None
            a = b-spin_power*val("fma_var","time_us") if spin_power is not None else None
            movement = LOGICAL_BYTES*val("l1")/(16<<10)
            c = b+movement
            cpu.append({"A_increment_above_spin_uJ":a, "B_arithmetic_proxy_uJ":b,
                        "C_arithmetic_plus_L1_proxy_uJ":c, "L1_movement_proxy_uJ":movement,
                        "reference_minus_C_uJ":val("ref_cpu")-c,
                        "reference_uJ":val("ref_cpu")})
            if "ref_gpu" not in data:
                continue
            g = val("gpu_fma_large")*FLOPS/(1<<30)
            launches = 4*val("gpu_empty_graph")/8
            launch_single = val("gpu_empty_single")
            move = LOGICAL_BYTES*val("gpu_copy_1m")/(2*(1<<20))
            c = g+launches+move
            gpu.append({"arithmetic_proxy_uJ":g, "four_nodes_graph_proxy_uJ":launches,
                        "single_launch_proxy_uJ":launch_single, "copy_proxy_uJ":move,
                        "composite_proxy_uJ":c, "reference_minus_composite_uJ":val("ref_gpu")-c,
                        "reference_uJ":val("ref_gpu"),
                        "per_op_graph_fma_minus_empty_uJ":
                        (val("gpu_fma_graph")-val("gpu_empty_graph"))/8})
        for name, items, field in (("cpu",cpu,"B_arithmetic_proxy_uJ"),("gpu",gpu,"arithmetic_proxy_uJ")):
            if not items:
                continue
            aggregate = {f: stats(x[f] for x in items) if all(x[f] is not None for x in items) else None
                         for f in items[0]}
            numerator, denominator = [x["reference_uJ"] for x in items], [x[field] for x in items]
            aggregate["reference_to_arithmetic_proxy"] = paired(numerator,denominator)
            if name == "cpu":
                measure = aggregate["A_increment_above_spin_uJ"]
                aggregate["A_resolved_positive"] = bool(measure and measure["nominal_95_interval"][0] > 0)
            result[name][key] = aggregate
    return result


def run(a, records, out):
    data = {name: {key:[rec[key] for rec in sorted(records,key=lambda d:d["block"])
                         if rec["condition"] == name] for key in (*KEYS, "time_us","idle_W")}
            for name in dict.fromkeys(rec["condition"] for rec in records)}
    summary = {"condition_slopes":{c:{k:stats(values) for k,values in rows.items()}
                                   for c,rows in data.items()}}
    if a.experiment == "n1":
        summary["matched_gap"] = n1(a,data)
        summary["scope"] = "The full classifier uses a separate synthetic task and is outside the layer search."
    elif a.experiment == "b1":
        # Endpoints and tolerances declared in PROTOCOL_B1.md before acquisition. The tolerance is 5% of
        # the archived 1.5 GHz confirmation mean, fixed from the archive and not from these data.
        archived = {"train": 35.6082, "infer": 0.2116}[a.operation]
        tolerance = 0.05*archived
        net = paired(data["ref_archived"]["net_uJ"], data["ref_cpu"]["net_uJ"])
        d = list(x-y for x,y in zip(data["ref_archived"]["net_uJ"], data["ref_cpu"]["net_uJ"]))
        n = len(d)
        m = sum(d)/n
        sd = (sum((x-m)**2 for x in d)/(n-1))**.5
        # one sided 95% bounds (90% interval) from the same t table family: t(0.95, n-1)
        T90 = {2: 6.313751515, 3: 2.919985580, 4: 2.353363435, 5: 2.131846786, 6: 2.015048373,
               7: 1.943180281, 8: 1.894578605, 9: 1.859548038, 10: 1.833112933, 11: 1.812461123,
               12: 1.795884819, 13: 1.782287556, 14: 1.770933396, 15: 1.761310136, 16: 1.753050356}
        h90 = T90[n]*sd/n**.5
        low95, high95 = net["difference"]["nominal_95_interval"]
        outcome = ("build effect: archived higher" if low95 > 0 else "build effect: archived lower" if high95 < 0
                   else "equivalent within the fixed tolerance" if -tolerance < m-h90 and m+h90 < tolerance
                   else "unresolved")
        summary["contrasts"] = {key: {"ref_archived_minus_ref_cpu": paired(data["ref_archived"][key], data["ref_cpu"][key])}
                                for key in ("net_uJ", "gross_uJ", "time_us")}
        summary["decision"] = {"archived_confirmation_net_uJ": archived, "tolerance_uJ": tolerance,
                               "difference_90_interval": [m-h90, m+h90], "outcome": outcome}
        summary["scope"] = "Pi 5 at 1.5 GHz, archived timed executable against the fixed count build in shared blocks."
    elif a.experiment == "c1":
        # Endpoints declared in PROTOCOL_C1.md before acquisition
        summary["contrasts"] = {key: {"ref_cpu_minus_torch_graph": paired(data["ref_cpu"][key], data["torch_graph"][key]),
                                      "torch_graph_minus_ref_gpu": paired(data["torch_graph"][key], data["ref_gpu"][key]),
                                      "ref_cpu_minus_ref_gpu": paired(data["ref_cpu"][key], data["ref_gpu"][key])}
                                for key in KEYS}
        summary["scope"] = "Jetson 10 W, EXP006 dependent training, three implementations in the same 16 blocks."
    elif a.experiment == "n3":
        summary["brackets"] = n3(data)
        summary["scope"] = "Microbenchmark proxies. Terms need not add on the reference execution path."
    elif a.experiment == "e5":
        summary["widths"] = {}
        for key in KEYS:
            contrasts = [paired(data[f"e5_cpu_{w}"][key],data[f"e5_graph_{w}"][key])
                         for w in a.widths]
            resolved = []
            for res in contrasts:
                low, high = res["difference"]["nominal_95_interval"]
                resolved.append("gpu" if low > 0 else "cpu" if high < 0 else None)
            summary["widths"][key] = {
                "cpu_minus_gpu": {str(w):r for w,r in zip(a.widths,contrasts)},
                "resolved_preference": dict(zip(map(str,a.widths),resolved)),
                "adjacent_reversal_brackets": [[x,y] for x,y,p,q in zip(a.widths,a.widths[1:],resolved,resolved[1:])
                                                if p and q and p != q]}
        summary["scope"] = "Square synthetic FP32 SGD, PyTorch eager CPU versus CUDA Graph q=8 at Jetson 10 W."
    else:
        summary["scope"] = "Fresh fixed-count four-thread OpenBLAS inference at native VDD_IN."
        summary["sensor_step_W"] = .155
        ratios = [.155*t/e for t,e in zip(data["ref_cpu"]["time_us"],data["ref_cpu"]["net_uJ"]) if e > 0]
        summary["resolution_ratio"] = stats(ratios) if ratios else None
        summary["blocks_with_nonpositive_net_slope"] = len(data["ref_cpu"]["net_uJ"])-len(ratios)
        summary["positive_net_interval"] = summary["condition_slopes"]["ref_cpu"]["net_uJ"]["nominal_95_interval"][0] > 0
    json_write(out/"summary.json",summary)
