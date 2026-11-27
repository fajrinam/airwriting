"""Membuat data uji (fixture) dari versi Python untuk dibandingkan dengan versi web."""
import json, sys
import numpy as np
P = sys.argv[1]
sys.path.insert(0, P)
from canvas import strokes_to_emnist
from cnn_numpy import NumpyCNN
from huruf_template import TEMPLATES, jitter_strokes, ALPHABET
from nlp_corrector import WordCorrector

rng = np.random.default_rng(123)
m = NumpyCNN(f"{P}/models/letter_cnn_lite_int8.npz")
cases = []
for i in range(52):
    ch = ALPHABET[i % 26]
    strokes = [[(int(round(x)), int(round(y))) for x, y in s] for s in jitter_strokes(TEMPLATES[ch], rng, 1.4)]
    img = strokes_to_emnist(strokes)
    cases.append({"huruf": ch, "strokes": strokes, "img": img.flatten().tolist(),
                  "probs": m.forward(img).tolist()})
cor = WordCorrector()
words = []
for w in ["RUNAH", "BELAJAP", "APOTIK", "SILAHKAN", "MAHASISSWA", "KOMPUTR", "FAJRIN", "RUBAH", "BUNDA", "UNISAN", "OUKU", "DIKERJAKAN"]:
    rows = []
    for k, ch in enumerate(w):
        p = rng.dirichlet(np.full(26, .3)) * .03
        p[ALPHABET.index(ch)] += rng.uniform(.5, .95)
        if k == 2: p[(ALPHABET.index(ch) + 1) % 26] += .35
        rows.append((p / p.sum()).tolist())
    r = cor.correct_probs(np.array(rows))
    words.append({"probs": rows, "raw": r.raw, "corrected": r.corrected, "final": r.final, "status": r.status,
                  "top": [c[0] for c in r.candidates[:3]]})
json.dump({"letters": cases, "words": words}, open("tests/fixture.json", "w"))
print("fixture:", len(cases), "huruf,", len(words), "kata")
