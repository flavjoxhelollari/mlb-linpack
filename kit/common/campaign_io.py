"""Checkpoint, serialize, and package an EXP006 acquisition."""
from contextlib import contextmanager
import csv
import fcntl
import json
from pathlib import Path
from statistics import mean, stdev
import tarfile
import traceback

T95 = {2: 12.706204736, 3: 4.302652730, 4: 3.182446305, 5: 2.776445105, 6: 2.570581836, 7: 2.446911851,
       8: 2.364624252, 9: 2.306004135, 10: 2.262157163, 11: 2.228138852, 12: 2.200985160, 13: 2.178812830,
       14: 2.160368656, 15: 2.144786688, 16: 2.131449546, 17: 2.119905299, 18: 2.109815578, 19: 2.100922040,
       20: 2.093024054, 21: 2.085963447, 22: 2.079613845, 23: 2.073873068, 24: 2.068657610, 25: 2.063898562,
       26: 2.059538553, 27: 2.055529439, 28: 2.051830516, 29: 2.048407142, 30: 2.045229642, 31: 2.042272456,
       32: 2.039513446}  # two sided 95% t quantiles for 2 to 32 blocks


def json_write(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def json_read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def csv_write(path, records):
    if not records:
        return
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="") as stream:
        # Columns from every record, in order of first appearance. Rows without a column write it empty.
        fields = list(dict.fromkeys(key for record in records for key in record))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def stats(values):
    values = list(values)
    center = mean(values)
    n = len(values)
    half = T95[n] * stdev(values) / n**.5 if n in T95 else None
    return {"n": n, "mean": center, "sd": stdev(values) if n > 1 else None,
            "nominal_95_interval": [center-half, center+half] if half is not None else None}


def run_checkpoint(stage, action, recoverable, attempts_per_launch=2):
    checkpoint = stage / "complete.json"
    if checkpoint.is_file():
        return json_read(checkpoint)
    stage.mkdir(parents=True, exist_ok=True)
    next_attempt = max([int(p.name.split("_")[-1]) for p in stage.glob("attempt_*")] or [0]) + 1
    for i in range(next_attempt, attempts_per_launch + 1):
        attempt = stage / f"attempt_{i:02d}"
        attempt.mkdir()
        print(f"Starting {attempt.relative_to(stage.parent)}", flush=True)
        try:
            result = action(attempt)
        except recoverable as error:
            (attempt / "error.txt").write_text(traceback.format_exc())
            print(f"Recorded invalid attempt at {attempt}: {error}", flush=True)
        except BaseException:
            (attempt / "error.txt").write_text(traceback.format_exc())
            raise
        else:
            json_write(checkpoint, {"attempt": attempt.name, "result": result})
            return json_read(checkpoint)
    raise RuntimeError(f"{stage.name} did not pass the data-quality checks. See {stage}.")


@contextmanager
def run_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def archive_results(out, target, status):
    json_write(out / "status.json", status)
    temp = target.with_suffix(".tmp")
    with tarfile.open(temp, "w:gz") as archive:
        archive.add(out, arcname=out.name)
    temp.replace(target)
    print(f"Archive: {target}", flush=True)
