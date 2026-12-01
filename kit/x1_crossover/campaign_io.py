"""Checkpoint, serialize, and package an EXP006 acquisition."""
from contextlib import contextmanager
import csv
import fcntl
import json
from pathlib import Path
from statistics import mean, stdev
import tarfile
import traceback

T95 = {2: 12.706204736, 3: 4.302652730, 4: 3.182446305, 5: 2.776445105,
       6: 2.570581836, 7: 2.446911851, 8: 2.364624252}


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
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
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
    for i in range(next_attempt, next_attempt + attempts_per_launch):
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
