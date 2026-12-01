#!/usr/bin/env python3
"""Render the N1 comparison or N3 proxy decomposition from an audited summary.json."""
import argparse
import csv
import json
from pathlib import Path

LABELS = {
    "ref_cpu":"OpenBLAS CPU", "ref_gpu":"cuBLAS Graph q=8",
    "torch_cpu":"PyTorch eager CPU", "torch_cuda":"PyTorch eager CUDA",
    "torch_graph":"PyTorch Graph q=8", "numpy":"NumPy CPU", "onnx":"ONNX Runtime CPU",
    "full_torch_cpu":"Full model, PyTorch CPU", "full_torch_cuda":"Full model, PyTorch CUDA",
}


def n1(data, target):
    import matplotlib.pyplot as plt
    names = list(data["condition_slopes"])
    fig, axes = plt.subplots(1,2,figsize=(10, max(3.2, len(names)*.36)),sharey=True)
    table = []
    for axis, key, title in zip(axes, ("net_uJ","gross_uJ"), ("Above idle", "Gross")):
        result = data["matched_gap"][key]
        for y,name in enumerate(names):
            item = data["condition_slopes"][name][key]
            mean = item["mean"]
            low, high = item["nominal_95_interval"]
            contrast = result["all_rows_vs_reference"].get(name,{})
            ratio = contrast.get("geometric_paired_ratio",{})
            interval = ratio.get("nominal_95_interval",[None,None])
            table.append([title,LABELS[name],mean,low,high,ratio.get("mean"),*interval,
                          name==result["declared_reference"],name.startswith("full_")])
            if mean <= 0:
                axis.text(.02,y,"See table",transform=axis.get_yaxis_transform(),va="center",fontsize=8)
                continue
            color = "#a15416" if name.startswith("full_") else "#205f75"
            axis.scatter(mean,y,color=color,s=22,zorder=3)
            if low > 0:
                axis.hlines(y,low,high,color=color,lw=1.2)
            elif high > 0:
                axis.hlines(y,mean,high,color=color,lw=1.2)
                axis.annotate("CI reaches ≤0",(mean,y),xytext=(0,6),textcoords="offset points",fontsize=7)
        axis.set_xscale("log")
        axis.set_title(title)
        axis.set_xlabel("Energy per operation (µJ)")
        axis.grid(axis="x",alpha=.25)
    axes[0].set_yticks(range(len(names)),[LABELS[n] for n in names])
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(target/"n1_gap.pdf")
    with (target/"n1_gap_table.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(("objective","condition","mean_uJ","low95_uJ","high95_uJ","paired_ratio",
                    "ratio_low95","ratio_high95","declared_reference","full_model"))
        w.writerows(table)


def n3(data, target):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(7,3.1),layout="constrained")
    processors = [name for name,d in data["brackets"].items() if d]
    component_sets = {
        "cpu":("B_arithmetic_proxy_uJ","L1_movement_proxy_uJ","reference_minus_C_uJ"),
        "gpu":("arithmetic_proxy_uJ","four_nodes_graph_proxy_uJ","copy_proxy_uJ","reference_minus_composite_uJ"),
    }
    labels = {"B_arithmetic_proxy_uJ":"Arithmetic proxy","arithmetic_proxy_uJ":"Arithmetic proxy",
              "L1_movement_proxy_uJ":"Copy proxy","copy_proxy_uJ":"Copy proxy",
              "four_nodes_graph_proxy_uJ":"Graph node proxy","reference_minus_C_uJ":"Remainder",
              "reference_minus_composite_uJ":"Remainder"}
    colors = {"Arithmetic proxy":"#207884","Copy proxy":"#75a69b",
              "Graph node proxy":"#aa7945","Remainder":"#aab2ba"}
    for axis,key,title in zip(axes,("net_uJ","gross_uJ"),("Above idle","Gross")):
        for y,name in enumerate(processors):
            x=0.0
            rows=data["brackets"][name][key]
            for field in component_sets[name]:
                value=rows[field]["mean"]
                label=labels[field]
                axis.barh(y,value,left=x,color=colors[label],label=label)
                x += value
            ref=rows["reference_uJ"]
            lo,hi=ref["nominal_95_interval"]
            axis.errorbar(x,y,xerr=[[x-lo],[hi-x]],color="#222222",fmt="o",markersize=3)
        axis.set_yticks(range(len(processors)),[p.upper() for p in processors])
        axis.set_title(title)
        axis.set_xlabel("Energy per EXP006 update (µJ)")
        axis.axvline(0,color="#222222",lw=.5)
    h,l=axes[0].get_legend_handles_labels()
    handles=dict(zip(l,h))
    axes[1].legend(handles.values(),handles.keys(),frameon=False,fontsize=7)
    fig.savefig(target/"n3_brackets.pdf")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    a=p.parse_args()
    data=json.loads(a.summary.read_text())
    if "matched_gap" in data:
        n1(data,a.summary.parent)
    elif "brackets" in data:
        n3(data,a.summary.parent)
    else:
        p.error("The summary is not an N1 or N3 campaign")
