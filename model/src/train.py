"""Fine-tune one small encoder with two heads:
  drunk  - 1 logit, "does this read like a drunk text?" trained on alcohol-word-free text
  vibes  - 7 logits (sad, salty, clingy, hype, confused, nervous, chill) from GoEmotions

Alcohol words are removed from every drunk-task training text (half the time deleted, half the
time swapped for a random everyday word), because every DRUNKTEXT positive contains one: without
this the model is just a keyword search. Run: python src/train.py [--raw] [--epochs 2]
"""
import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoModel, AutoTokenizer

from build_data import VIBES, strip_booze

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BASE = "sentence-transformers/all-MiniLM-L6-v2"


class DrunkOrNah(nn.Module):
    def __init__(self, base=BASE):
        super().__init__()
        self.enc = AutoModel.from_pretrained(base)
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.drunk = nn.Linear(h, 1)
        self.vibes = nn.Linear(h, len(VIBES))

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        pooled = self.drop((out * m).sum(1) / m.sum(1).clamp(min=1e-6))
        return self.drunk(pooled).squeeze(-1), self.vibes(pooled)


def load(name):
    return [json.loads(l) for l in open(DATA / name, encoding="utf-8")]


def word_pool(rows, n=50000, seed=0):
    rng = random.Random(seed)
    c = Counter(w for r in rows if r["label"] == 0 for w in r["text"].lower().split() if w.isalpha())
    words, freqs = zip(*c.most_common(5000))
    return rng.choices(words, weights=freqs, k=n)


def prep(text, raw, rng=None, pool=None):
    if raw:
        return text
    if rng is not None and rng.random() < 0.5:
        return strip_booze(text, rng, pool)
    return strip_booze(text)


@torch.no_grad()
def predict(model, tok, texts, device, bs=256, max_len=96):
    model.eval()
    d, v = [], []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        a, b = model(enc["input_ids"], enc["attention_mask"])
        d.append(torch.sigmoid(a).float().cpu())
        v.append(torch.sigmoid(b).float().cpu())
    model.train()
    return torch.cat(d).numpy(), torch.cat(v).numpy()


def evaluate(model, tok, device, rows, vrows, raw):
    texts = [prep(r["text"], raw) for r in rows]
    p, _ = predict(model, tok, texts, device)
    y = np.array([r["label"] for r in rows])
    res = {"auc_all": roc_auc_score(y, p)}
    for src in ("tfln", "reddit"):
        idx = [i for i, r in enumerate(rows) if r["source"] == src]
        res[f"auc_{src}"] = roc_auc_score(y[idx], p[idx])
    _, pv = predict(model, tok, [r["text"] for r in vrows], device)
    yv = np.array([[int(v in r["vibes"]) for v in VIBES] for r in vrows])
    res["vibe_macro_f1"] = f1_score(yv, (pv > 0.35).astype(int), average="macro", zero_division=0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true", help="keep alcohol words (the keyword-cheat model)")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap training rows")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or (ROOT / "runs" / ("minilm_raw" if a.raw else "minilm_masked")))
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    rng = random.Random(0)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(BASE)
    model = DrunkOrNah().to(device)

    train = load("drunk_train.jsonl")
    # texts are the target genre: show TFLN rows 3x
    train = train + [r for r in train if r["source"] == "tfln"] * 2
    if a.limit:
        rng.shuffle(train)
        train = train[: a.limit]
    val, vtrain, vval = load("drunk_val.jsonl"), load("vibe_train.jsonl"), load("vibe_val.jsonl")
    pool = word_pool(train)
    pos_w = torch.tensor(sum(r["label"] == 0 for r in train) / max(1, sum(r["label"] == 1 for r in train)), device=device)

    steps_per_epoch = math.ceil(len(train) / a.bs)
    total = int(steps_per_epoch * a.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / (0.06 * total)) * max(0.0, (total - s) / (total * 0.94)))
    bce_d = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    bce_v = nn.BCEWithLogitsLoss()

    order, vorder = [], []
    best, t0, log = -1, time.time(), []
    for step in range(total):
        if not order:
            order = list(range(len(train)))
            rng.shuffle(order)
        if len(vorder) < a.bs:
            vorder = list(range(len(vtrain)))
            rng.shuffle(vorder)
        bi = [order.pop() for _ in range(min(a.bs, len(order)))]
        vi = [vorder.pop() for _ in range(a.bs)]
        dt = [prep(train[i]["text"], a.raw, rng, pool) for i in bi]
        dy = torch.tensor([train[i]["label"] for i in bi], dtype=torch.float, device=device)
        vt = [vtrain[i]["text"] for i in vi]
        vy = torch.tensor([[int(v in vtrain[i]["vibes"]) for v in VIBES] for i in vi], dtype=torch.float, device=device)

        enc = tok(dt + vt, padding=True, truncation=True, max_length=a.max_len, return_tensors="pt").to(device)
        ld, lv = model(enc["input_ids"], enc["attention_mask"])
        n = len(dt)
        loss = bce_d(ld[:n], dy) + bce_v(lv[n:], vy)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()

        if step % 100 == 0:
            print(f"step {step}/{total} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        if (step + 1) % (steps_per_epoch // 2) == 0 or step == total - 1:
            res = evaluate(model, tok, device, val, vval, a.raw)
            res["step"] = step + 1
            log.append(res)
            print("VAL", {k: round(v, 4) for k, v in res.items()}, flush=True)
            score = res["auc_tfln"] + res["auc_reddit"] + res["vibe_macro_f1"]
            if score > best:
                best = score
                torch.save(model.state_dict(), out / "model.pt")
    json.dump({"args": vars(a), "val_log": log, "base": BASE}, open(out / "train_log.json", "w"), indent=1)
    tok.save_pretrained(out)
    print("done", out)


if __name__ == "__main__":
    main()
