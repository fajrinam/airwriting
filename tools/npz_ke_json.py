"""
npz_ke_json.py — Mengonversi model huruf .npz (hasil notebook Colab) menjadi
model/letter_cnn.json yang dibaca versi web (js/cnn.js).

Pemakaian:
  python tools/npz_ke_json.py path/ke/letter_cnn_lite_int8.npz  model/letter_cnn.json

Bobot int8 disimpan apa adanya (+ skala per-kanal) sehingga file tetap kecil;
float16/float32 disimpan sebagai float32. Semua data di-encode base64.
"""
import base64
import json
import sys

import numpy as np


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def main(src, dst):
    d = np.load(src, allow_pickle=False)
    out = {"spec": json.loads(str(d["spec"])),
           "meta": json.loads(str(d["meta"])) if "meta" in d.files else {},
           "weights": {}}
    for k in d.files:
        if not k.startswith("L") or k.endswith("_scale"):
            continue
        w = d[k]
        if f"{k}_scale" in d.files:
            s = d[f"{k}_scale"].astype(np.float32)
            out["weights"][k] = {"dtype": "int8", "shape": list(w.shape), "data": b64(w.astype(np.int8)),
                                 "scale": b64(s), "scale_shape": list(s.shape)}
        else:
            out["weights"][k] = {"dtype": "float32", "shape": list(w.shape), "data": b64(w.astype(np.float32))}
    with open(dst, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    n = sum(int(np.prod(v["shape"])) for v in out["weights"].values())
    print(f"{src} -> {dst}: {len(out['spec'])} layer, {n:,} bobot")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "letter_cnn_lite_int8.npz",
         sys.argv[2] if len(sys.argv) > 2 else "model/letter_cnn.json")
