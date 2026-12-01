"""Build the frozen T1 inputs from the recovered EXP-2026-006 compute logs.

Runs the data section of build_exp006_classifier.py unchanged, so features, labels and the condition
level split are the ones behind the frozen checkpoint. Writes features.npz and expected_predictions.npy
(the frozen checkpoint's predictions on the held-out windows, computed in float32 on the CPU).
Usage, from the folder that holds experiments/EXP-2026-006:
  python3 -I make_t1_inputs.py BUILD_SCRIPT CHECKPOINT OUTDIR
"""
import contextlib, io, sys
from pathlib import Path
import numpy as np, torch
src = Path(sys.argv[1]).read_text()
ns = {"__name__": "data_only"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src[:src.index("class TinyMLP")], "build_exp006_classifier.py", "exec"), ns)
out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
x_train = np.stack([r["x"] for r in ns["train_rows"]]).astype(np.float32)
x_test = np.stack([r["x"] for r in ns["test_rows"]]).astype(np.float32)
np.savez(out / "features.npz", x_train=x_train, y_train=ns["y_train"], x_test=x_test, y_test=ns["y_test"],
         test_condition=np.array([r["condition"] for r in ns["test_rows"]]),
         groups=np.array(ns["groups"]))
ck = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
sd = ck["model_state_dict"]
x = torch.from_numpy((x_test - np.asarray(ck["mean"], np.float32)) / np.asarray(ck["std"], np.float32))
with torch.no_grad():
    pred = (torch.relu(x @ sd["fc1.weight"].T + sd["fc1.bias"]) @ sd["fc2.weight"].T + sd["fc2.bias"]).argmax(1)
np.save(out / "expected_predictions.npy", pred.numpy().astype(np.int64))
print(len(x_train), len(x_test), float((pred.numpy() == ns["y_test"]).mean()))
