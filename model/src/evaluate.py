"""Test-set evaluation for Drunk or Nah? Writes results/results.json and prints a markdown table.

Compares, on the held-out test split (positives = DRUNKTEXT's own held-out file):
  - keyword rule: "does the text contain an alcohol word?"
  - TF-IDF + logistic regression, with and without alcohol words
  - MiniLM trained with alcohol words (raw) and without (masked, the shipped model)
Also checks how much typos alone move the score, and the vibe head on GoEmotions test.
Run from src/: python evaluate.py
"""
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoTokenizer

from build_data import VIBES, has_booze, strip_booze
from train import DrunkOrNah, load, predict

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def add_typos(t, rng, rate=0.08):
    """Thumb chaos: swap neighbours, double letters, drop letters."""
    out = list(t)
    i = 0
    while i < len(out) - 1:
        if out[i].isalpha() and rng.random() < rate:
            k = rng.random()
            if k < 0.4:
                out[i], out[i + 1] = out[i + 1], out[i]
            elif k < 0.7:
                out.insert(i, out[i])
                i += 1
            else:
                del out[i]
        i += 1
    return "".join(out)


def aucs(y, p, src):
    y, p, src = np.array(y), np.array(p), np.array(src)
    return {s: round(float(roc_auc_score(y[src == s], p[src == s])), 3) for s in ("tfln", "reddit")}


def boot_ci(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.array(y), np.array(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], p[i]))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tr, te = load("drunk_train.jsonl"), load("drunk_test.jsonl")
    y = [r["label"] for r in te]
    src = [r["source"] for r in te]
    raw_t = [r["text"] for r in te]
    mask_t = [strip_booze(t) for t in raw_t]
    res = {"n_test": len(te), "n_pos": int(sum(y))}
    rows = {}

    rows["Keyword rule (mentions alcohol)"] = {"sees_alcohol_words": True, **aucs(y, [has_booze(t) for t in raw_t], src)}
    for name, fn, test_t in (("TF-IDF + LR", lambda t: t, raw_t), ("TF-IDF + LR, alcohol words removed", strip_booze, mask_t)):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        X = v.fit_transform([fn(r["text"]) for r in tr])
        m = LogisticRegression(max_iter=3000, C=4, class_weight="balanced").fit(X, [r["label"] for r in tr])
        rows[name] = {"sees_alcohol_words": fn is not strip_booze, **aucs(y, m.predict_proba(v.transform(test_t))[:, 1], src)}

    def run(name):
        d = RUNS / name
        tok = AutoTokenizer.from_pretrained(d)
        mdl = DrunkOrNah().to(device)
        mdl.load_state_dict(torch.load(d / "model.pt", map_location=device))
        return mdl, tok

    if (RUNS / "minilm_raw" / "model.pt").exists():
        mdl, tok = run("minilm_raw")
        p, _ = predict(mdl, tok, raw_t, device)
        rows["MiniLM, trained with alcohol words"] = {"sees_alcohol_words": True, **aucs(y, p, src)}
        p, _ = predict(mdl, tok, mask_t, device)
        rows["  same model, alcohol words removed at test time"] = {"sees_alcohol_words": False, **aucs(y, p, src)}
        del mdl

    mdl, tok = run("minilm_masked")
    p, _ = predict(mdl, tok, mask_t, device)
    rows["**MiniLM, alcohol words removed (shipped)**"] = {"sees_alcohol_words": False, **aucs(y, p, src)}
    ti = [i for i, s in enumerate(src) if s == "tfln"]
    res["shipped_auc_tfln_ci95"] = boot_ci(np.array(y)[ti], p[ti])
    res["shipped_scores_test"] = {"pos_median": float(np.median(p[np.array(y) == 1])),
                                  "neg_median": float(np.median(p[np.array(y) == 0])),
                                  "neg_pct": {q: float(np.percentile(p[np.array(y) == 0], q)) for q in (50, 75, 90, 95)},
                                  "pos_pct": {q: float(np.percentile(p[np.array(y) == 1], q)) for q in (25, 50, 75)}}
    res["drunk"] = rows

    # typos: do they move the score? (the app's "thumb chaos" meter handles typos separately)
    rng = random.Random(0)
    sober = [t for t, l in zip(mask_t, y) if l == 0][:2000]
    p0, _ = predict(mdl, tok, sober, device)
    p1, _ = predict(mdl, tok, [add_typos(t, rng) for t in sober], device)
    res["typo_shift_on_sober_texts"] = round(float(np.mean(p1 - p0)), 4)

    # vibes
    vt = load("vibe_test.jsonl")
    _, pv = predict(mdl, tok, [r["text"] for r in vt], device)
    yv = np.array([[int(v in r["vibes"]) for v in VIBES] for r in vt])
    best_t = {}
    vv = load("vibe_val.jsonl")
    _, pvv = predict(mdl, tok, [r["text"] for r in vv], device)
    yvv = np.array([[int(v in r["vibes"]) for v in VIBES] for r in vv])
    for j, v in enumerate(VIBES):  # thresholds picked on validation only
        best_t[v] = max(np.arange(0.1, 0.9, 0.05), key=lambda t: f1_score(yvv[:, j], pvv[:, j] > t, zero_division=0))
    pred = np.stack([pv[:, j] > best_t[v] for j, v in enumerate(VIBES)], 1)
    res["vibes"] = {v: round(float(f1_score(yv[:, j], pred[:, j], zero_division=0)), 3) for j, v in enumerate(VIBES)}
    res["vibes"]["macro_f1"] = round(float(f1_score(yv, pred, average="macro", zero_division=0)), 3)
    res["vibe_thresholds"] = {k: round(float(t), 2) for k, t in best_t.items()}

    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(res, open(ROOT / "results" / "results.json", "w"), indent=1)
    print("| Model | Sees alcohol words | AUC texts (TFLN) | AUC r/drunk |\n|---|---|---|---|")
    for k, r in rows.items():
        print(f"| {k} | {'yes' if r['sees_alcohol_words'] else 'no'} | {r['tfln']} | {r['reddit']} |")
    print(json.dumps({k: v for k, v in res.items() if k != "drunk"}, indent=1))


if __name__ == "__main__":
    main()
