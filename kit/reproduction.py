"""N5: re-run the original acquisitions and analyze independent boot/session means."""
import argparse
from datetime import date
import hashlib
from pathlib import Path
import re
import shutil
from statistics import mean, stdev
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE/name) for name in ("common","pi","jetson")]
from campaign_io import archive_results, csv_write, json_read, json_write, rows, run_lock
import run_jetson as original_jet
import run_pi as original_pi
import run_pi_matched as pi
import exp006_paired_training as jet


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def version(args, optional=False):
    try:
        p = subprocess.run(args,capture_output=True,text=True,timeout=30,check=True)
        return (p.stdout+p.stderr).strip()
    except (OSError, subprocess.SubprocessError):
        if not optional:
            raise
        return "unavailable"


def file_value(path):
    p = Path(path)
    return p.read_text().strip() if p.is_file() else "unavailable"


def freeze(path,value):
    if path.exists() and json_read(path) != value:
        raise RuntimeError(f"Fingerprint or session metadata differs at {path}")
    if not path.exists():
        json_write(path,value)


def binary_libraries(binary):
    output = version(["ldd",str(binary)])
    if "not found" in output:
        raise RuntimeError(f"Missing runtime libraries for {binary}: {output}")
    lib_files = {}
    for line in output.splitlines():
        match = re.search(r"(/\S+)\s+\(0x",line)
        if match:
            candidate = Path(match[1])
            lib_files[candidate.name] = sha(candidate.resolve())
    return lib_files


def fingerprint(board, paths, operands):
    pkg = version(["dpkg-query","-W",
                   "-f=${db:Status-Abbrev} ${Package} ${Version}\\n",
                   "libopenblas*", "libcublas*", "cuda-cudart*", "nvidia-l4t-core", "gcc"],optional=True)
    if pkg == "unavailable":
        p = subprocess.run(["dpkg-query","-W","-f=${db:Status-Abbrev} ${Package} ${Version}\\n",
                            "libopenblas*","libcublas*","cuda-cudart*","nvidia-l4t-core","gcc"],
                           capture_output=True,text=True,timeout=30)
        pkg = p.stdout
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    return {
        "board":board, "os":file_value("/etc/os-release"), "kernel":version(["uname","-srvmo"]),
        "l4t":file_value("/etc/nv_tegra_release"), "compiler":version(["gcc","--version"]),
        "cuda":version([nvcc,"--version"],optional=True) if board == "jetson" else None,
        "power_mode":jet.check_mode() if board == "jetson" else [1500000,2400000],
        "pmic_firmware":version(["vcgencmd","version"]) if board == "pi" else None,
        "packages": sorted(line for line in pkg.splitlines() if line.startswith("ii")),
        "python":sys.version, "numpy":__import__("numpy").__version__,
        "binaries":{name:{"sha256":sha(path),"libraries":binary_libraries(path)}
                    for name,path in paths.items()},
        "operands":{p.name:sha(p) for p in sorted(operands.glob("*.bin"))},
        "runner_sources": {str(p.relative_to(HERE)): sha(p) for folder in ("common","pi","jetson")
                           for p in sorted((HERE/folder).glob("*.py"))},
    }


def run(a,root):
    max_sessions = 4 if a.device == "jetson" else 12
    if not 1 <= a.session <= max_sessions or (a.operator == "A") != (a.session % 2 == 1):
        raise SystemExit(f"Use odd sessions for A, even for B, within 1 to {max_sessions}")
    root.mkdir(parents=True,exist_ok=True)
    session = root/f"session_{a.session:02d}_{a.operator}"
    project = (a.project or Path.home()/("MLB/task13_jetson_v1_final" if a.device == "jetson" else "MLB_EXP006_CPU")).resolve()
    log = a.operator_log.resolve()
    if not log.is_file() or not log.read_text().strip():
        raise SystemExit("Create a nonempty operator log before the run. Use 'No deviations' if applicable.")
    target = root.parent/(root.name+f"_{session.name}_results.tar.gz")
    with run_lock(root):
        session.mkdir(exist_ok=True)
        status = {"complete":False}
        try:
            previous = sorted(p for p in root.glob("session_*") if p != session)
            if len(previous) != a.session-1 or any(not json_read(p/"status.json")["complete"] for p in previous):
                raise RuntimeError("Complete prior sessions in sequence before starting this one.")
            boot = file_value("/proc/sys/kernel/random/boot_id")
            prior_meta = [json_read(p/"session.json") for p in previous]
            if any(row["boot_id"] == boot for row in prior_meta):
                raise RuntimeError("Reboot before starting the next session.")
            meta_path = session/"session.json"
            today = json_read(meta_path)["date"] if meta_path.exists() else date.today().isoformat()
            if prior_meta and not 0 <= (date.fromisoformat(today)-date.fromisoformat(prior_meta[0]["date"])).days <= 6:
                raise RuntimeError("The session falls outside the declared seven-day window.")
            freeze(meta_path, {"session":a.session,"operator":a.operator,"device":a.device,"boot_id":boot,"date":today})
            shutil.copyfile(log,session/"operator_log.txt")
            if a.device == "jetson":
                cpu, refs = original_jet.prepare(session,project)
                record = fingerprint(a.device,{"reference_cpu":cpu,"reference_gpu":jet.GPU},jet.OPERANDS)
                freeze(root/"software_fingerprint.json",record)
                freeze(session/"software_fingerprint.json",record)
                if not (session/"paired_slopes.csv").is_file():
                    original_jet.paired_study(session,cpu,refs)
                data = rows(session/"paired_slopes.csv")
            else:
                source, binary, operands, rails = original_pi.prepare(session,project)
                record = fingerprint(a.device,{"reference_cpu":binary},operands)
                freeze(root/"software_fingerprint.json",record)
                freeze(session/"software_fingerprint.json",record)
                raw = session/"paired_slopes.csv"
                from analyze_pi5 import integrate
                data = []
                if raw.exists():
                    data = rows(raw)
                else:
                    with pi.clocks(session) as clock:
                        original_pi.run_checkpoint(session/"smoke",lambda d:
                            original_pi.collect_block(d,source,binary,operands,clock,rails,1,True),
                            original_pi.RECOVERABLE)
                        for b in (4,5,6):
                            report = original_pi.run_checkpoint(session/f"paired_{b:02d}",lambda d:
                                original_pi.collect_block(d,source,binary,operands,clock,rails,b),original_pi.RECOVERABLE)
                            data.extend(report["result"])
                    csv_write(raw,data)
            if len(data) != (16 if a.device == "jetson" else 12):
                raise RuntimeError("Original campaign returned incomplete slopes")
            shutil.copyfile(HERE/a.device/"archived_confirmation.csv",session/"archived_confirmation.csv")
            status["complete"] = True
            (session/"error.txt").unlink(missing_ok=True)
        except (Exception,KeyboardInterrupt) as error:
            status["error"] = str(error)
            (session/"error.txt").write_text(traceback.format_exc())
            print(f"{error}\nDetails: {session/'error.txt'}",file=sys.stderr,flush=True)
        archive_results(session,target,status)
    return 0 if status["complete"] else 1


def values(data, board):
    result = []
    for block in sorted({int(r["block"]) for r in data}):
        chunk = [r for r in data if int(r["block"]) == block]
        if board == "jetson":
            lo, = [r for r in chunk if r["condition"]=="cpu_1t"]
            hi, = [r for r in chunk if r["condition"]=="gpu"]
            low = [float(lo[k]) for k in ("net_uJ","gross_uJ")]
            high = [float(hi[k]) for k in ("net_uJ","gross_uJ")]
        else:
            low, high = ([sum(float(r[k]) for r in chunk if int(r["frequency_kHz"]) == f)
                          for k in ("net_uJ","gross_uJ")] for f in (1500000,2400000))
        result.append({"ref_net_uJ":low[0],"ref_gross_uJ":low[1],
                       "paired_net_uJ":low[0]-high[0],"paired_gross_uJ":low[1]-high[1]})
    return result


def analyze(root,board):
    from scipy.stats import t
    sessions = sorted(root.glob("session_*"))
    n_expected = 4 if board == "jetson" else 12
    if len(sessions) != n_expected:
        raise SystemExit(f"Expected {n_expected} completed sessions in {root}; have {len(sessions)}")
    groups = {"A":[], "B":[]}
    metadata = []
    frozen = json_read(root/"software_fingerprint.json")
    for s in sessions:
        if not json_read(s/"status.json")["complete"] or frozen != json_read(s/"software_fingerprint.json"):
            raise SystemExit(f"Missing complete result or fingerprint mismatch: {s}")
        m = json_read(s/"session.json")
        if m["device"] != board or len(metadata)+1 != m["session"]:
            raise SystemExit(f"Unexpected session metadata: {s}")
        metadata.append(m)
        v = values(rows(s/"paired_slopes.csv"),board)
        if len(v) != (8 if board=="jetson" else 3):
            raise SystemExit(f"Incorrect block count: {s}")
        groups[m["operator"]].append(v)
    if len({m["boot_id"] for m in metadata}) != n_expected:
        raise SystemExit("Sessions share a boot ID.")
    if any(m["operator"] != ("A" if m["session"]%2 else "B") for m in metadata):
        raise SystemExit("Operators did not alternate.")
    dates = sorted(date.fromisoformat(m["date"]) for m in metadata)
    if (dates[-1]-dates[0]).days > 6:
        raise SystemExit("Sessions span more than one week.")
    old = values(rows(sessions[0]/"archived_confirmation.csv"),board)
    def session_means(group,k):
        return [mean(b[k] for b in session) for session in group]
    def interval(a,level=.95):
        half = t.ppf((1+level)/2,len(a)-1)*stdev(a)/len(a)**.5
        return [float(mean(a)-half),float(mean(a)+half)]
    def welch(a,b):
        va,vb = stdev(a)**2/len(a),stdev(b)**2/len(b)
        denominator = va**2/(len(a)-1)+vb**2/(len(b)-1)
        df = (va+vb)**2/denominator if denominator else float("inf")
        half = t.ppf(.95,df)*(va+vb)**.5
        return [float(mean(b)-mean(a)-half),float(mean(b)-mean(a)+half)]
    def variance_components(group,k):
        within = mean(stdev([b[k] for b in s])**2 for s in group)
        between_raw = stdev(session_means(group,k))**2-within/len(group[0])
        return {"within_boot_block_variance_uJ2":within,
                "between_boot_variance_uJ2":max(0,between_raw),"untruncated_between_boot":between_raw}
    output = {}
    for k in old[0]:
        a,b = (session_means(groups[name],k) for name in ("A","B"))
        inside = welch(a,b)
        margin = .10*abs(mean(a))
        outcome = ("equivalent" if -margin < inside[0] <= inside[1] < margin else
                   "different" if inside[1] < -margin or inside[0] > margin else "unresolved")
        entry = {"archived_block_mean":mean(v[k] for v in old),
                 "A": {"boot_means":a,"mean":mean(a),"95_interval":interval(a),
                       "variance_components":variance_components(groups["A"],k)},
                 "B": {"boot_means":b,"mean":mean(b),"95_interval":interval(b),
                       "variance_components":variance_components(groups["B"],k)}}
        for name in ("A","B"):
            entry[name]["difference_from_archive"] = entry[name]["mean"] - entry["archived_block_mean"]
        if k.startswith("ref_"):
            entry.update(welch_90pct_B_minus_A=inside, margin_uJ=margin, outcome=outcome)
        output[k] = entry
    output["reversal_by_operator"] = {name:
        output["paired_net_uJ"][name]["95_interval"][1] < 0 <
        output["paired_gross_uJ"][name]["95_interval"][0] for name in ("A","B")}
    json_write(root/"n5_summary.json",output)
    print(root/"n5_summary.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("board",choices=("jetson","pi"))
    a = p.parse_args()
    analyze(a.root,a.board)
