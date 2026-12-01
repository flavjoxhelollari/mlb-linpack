"""E5: vary square layer width at fixed batch size and fixed execution semantics."""
from hashlib import sha256
from pathlib import Path

import numpy as np

import validate_outputs as validation


def prepare(out, widths):
    cases, digests = {}, {}
    for width in widths:
        folder = out/"geometry_operands"/f"width_{width}"
        folder.mkdir(parents=True,exist_ok=True)
        draws = np.random.Generator(np.random.PCG64(261117+width))
        # A signed, permuted Walsh matrix fixes the condition number independently
        # of width. Scaling the columns gives a nontrivial, reproducible spectrum.
        signs = draws.choice([-1, 1], 256)
        columns = draws.permutation(256)[:width]
        rows = draws.permutation(256)
        x = np.array([[signs[i] * (1 if (int(row)&int(col)).bit_count()%2==0 else -1)
                       for col in columns] for i,row in enumerate(rows)],dtype="<f4")
        x *= np.linspace(.5,1,width,dtype="<f4")
        w = draws.uniform(-1,1,(width,width)).astype("<f4")
        y = draws.uniform(-1,1,(256,width)).astype("<f4")
        arrays = {"X":x, "Y":y, "W0":w, "W_infer":w,
                  "X_infer_bank":x[:16], "eta_eff":np.array([.5/256],dtype="<f4")}
        payload = {name+".f32le.bin":values.tobytes() for name,values in arrays.items()}
        payload["dims.txt"] = f"256 {width} {width} 1 16\n".encode()
        for name, contents in payload.items():
            dest = folder/name
            if dest.exists() and dest.read_bytes() != contents:
                raise RuntimeError(f"E5 frozen operand differs: {dest}")
            dest.write_bytes(contents)
        digests[str(width)] = {k:sha256(v).hexdigest() for k,v in payload.items()}
        expected = validation.load(folder)
        expected["ladder"] = False
        expected["Wstar"] = (expected["X"].T@expected["Y"])/np.square(expected["X"]).sum(axis=0)[:,None]
        cases[width] = folder,expected
    return cases,digests
