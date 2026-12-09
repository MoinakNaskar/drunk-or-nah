"""Build the Drunk or Nah? training data.

Drunk task (binary): positives are the DRUNKTEXT texts (Shetty, Joshi & Kanhere, INLG 2026),
negatives are the other texts from the *same* two source corpora they were filtered from:
  - TFLN (Texts From Last Night): 80k short texts, 2.4k of them in DRUNKTEXT
  - r/drunk (posts + comments, 2012-2018): 715k items, 61k of them in DRUNKTEXT
Because negatives come from the same sources (r/drunk negatives are even on the same topic),
the model cannot win by learning "Reddit vs SMS style". Positive:negative ratio is the same
(1:4) in both sources so the source itself carries no label information.

Vibe task (multi-label): GoEmotions (simplified), 27 emotions + neutral, grouped into 7 vibes.

Outputs data/*.jsonl. Run: python src/build_data.py
"""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data_src" / "raw"
OUT = ROOT / "data"
RATIO = 4             # negatives per positive, same in every source
REDDIT_POS_CAP = 30000
SEED = 13

VIBES = ["sad", "salty", "clingy", "hype", "confused", "nervous", "chill"]
GOEMO_TO_VIBE = {
    "sadness": "sad", "grief": "sad", "disappointment": "sad", "remorse": "sad",
    "anger": "salty", "annoyance": "salty", "disapproval": "salty", "disgust": "salty",
    "love": "clingy", "caring": "clingy", "desire": "clingy",
    "joy": "hype", "excitement": "hype", "amusement": "hype", "gratitude": "hype",
    "optimism": "hype", "pride": "hype", "admiration": "hype", "relief": "hype",
    "confusion": "confused", "curiosity": "confused", "surprise": "confused", "realization": "confused",
    "fear": "nervous", "nervousness": "nervous", "embarrassment": "nervous",
    "neutral": "chill",
    # "approval" is too weak a signal to map to anything fun: dropped
}

# words that give the game away; used for the keyword-free test and for masking augmentation
BOOZE = re.compile(
    r"\b(drunk\w*|drank|drink\w*|beers?|wines?|vodka|tequila|whiske?y|rum|shots?|booze\w*|alcohol\w*|"
    r"hammered|wasted|tipsy|sober\w*|hangover\w*|hung ?over|liquor|sloshed|buzzed|plastered|intoxicated|"
    r"margaritas?|jager\w*|keg\w*|pints?|bourbon|gin|cocktails?|bartender\w*|bars?|brew\w*|ipa|"
    r"blackout|blacked out|boozy|wino|smashed|lit|turnt|crunk|bac|sobri\w*|inebriat\w*|binge\w*|liquors|"
    r"alcoholics?|tequilas|vodkas|hangovers|bartend\w*|pregame\w*|pre-game\w*|shotgun\w*|wasted|ethanol|bevvies|bevs?)\b",
    re.I,
)


def has_booze(t: str) -> bool:
    return bool(BOOZE.search(t))


def strip_booze(t: str, rng=None, pool=None) -> str:
    """Remove the alcohol words. With rng+pool, replace each with a word sampled from ordinary
    (sober) text instead, so the gap itself is not a clue. The app always deletes."""
    if rng is not None and pool is not None:
        t = BOOZE.sub(lambda m: rng.choice(pool), t)
    else:
        t = BOOZE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def detok(t: str) -> str:
    """Undo the Reddit dump's word tokenisation: "i ' m drunk ." -> "i'm drunk." """
    t = re.sub(r"\s+' \s*", "'", t)
    t = re.sub(r"\s+'\s+", "'", t)
    t = re.sub(r"\s+([.,!?;:%)\]])", r"\1", t)
    t = re.sub(r"([(\[])\s+", r"\1", t)
    t = re.sub(r"\s+n't", "n't", t)
    t = re.sub(r"\.\s\.\s\.", "...", t)
    t = re.sub(r"!\s!", "!!", t)
    t = re.sub(r"\?\s\?", "??", t)
    return re.sub(r"\s+", " ", t).strip()


def key(t: str) -> str:
    return re.sub(r"\W+", "", t.lower())


def bucket(t: str) -> float:
    return int(hashlib.md5(key(t).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def ok(t: str) -> bool:
    return 2 <= len(t.split()) and len(t) <= 600 and "http" not in t and t not in ("[deleted]", "[removed]")


def lines(p):
    return [l.strip() for l in open(p, encoding="utf-8") if l.strip()]


def main():
    rng = random.Random(SEED)
    OUT.mkdir(exist_ok=True)
    drunk_train = set(lines(RAW / "train-drunk-texts-data.txt"))
    drunk_held = set(lines(RAW / "heldout-drunk-texts-data.txt"))
    drunk_all = drunk_train | drunk_held

    def split_of(t, label):
        if label == 1:
            if t in drunk_held:
                return "test"
            return "val" if bucket(t) < 0.06 else "train"
        b = bucket(t)
        return "test" if b < 0.10 else ("val" if b < 0.16 else "train")

    rows = {"tfln": [], "reddit": []}
    for l in open(RAW / "tfln" / "TFLN-texts.jsonl", encoding="utf-8"):
        t = json.loads(l)["text"].strip()
        lab = int(t in drunk_all)
        t = re.sub(r"\s+", " ", t)
        if ok(t):
            rows["tfln"].append((t, lab, split_of(json.loads(l)["text"].strip(), lab)))
    for l in open(RAW / "reddit" / "drunk-reddit-comments.jsonl", encoding="utf-8"):
        raw = json.loads(l)["body"].strip()
        lab = int(raw in drunk_all)
        t = detok(raw)
        if ok(t):
            rows["reddit"].append((t, lab, split_of(raw, lab)))
    for l in open(RAW / "reddit" / "drunk-reddit.jsonl", encoding="utf-8"):
        d = json.loads(l)
        title, body = d["title"].strip(), d["selftext"].strip()
        comb = f"{title} {body}".strip()
        hit = next((c for c in (comb, body, title) if c and c in drunk_all), None)
        raw, lab = (hit, 1) if hit else (comb, 0)
        t = detok(raw)
        if ok(t):
            rows["reddit"].append((t, lab, split_of(raw, lab)))

    # dedupe; drop texts that appear with both labels
    out = []
    for src, rs in rows.items():
        seen, labs = {}, {}
        for t, lab, sp in rs:
            k = key(t)
            labs.setdefault(k, set()).add(lab)
            seen.setdefault(k, (t, lab, sp))
        uniq = [v for k, v in seen.items() if len(labs[k]) == 1]
        pos = [r for r in uniq if r[1] == 1]
        neg = [r for r in uniq if r[1] == 0]
        rng.shuffle(pos)
        rng.shuffle(neg)
        if src == "reddit":
            pos = pos[:REDDIT_POS_CAP]
        # same ratio per split so no split is skewed
        for sp in ("train", "val", "test"):
            p = [r for r in pos if r[2] == sp]
            n = [r for r in neg if r[2] == sp][: RATIO * len(p)]
            for t, lab, _ in p + n:
                out.append({"text": t, "label": lab, "source": src, "split": sp, "booze_word": has_booze(t)})
        print(src, "unique", len(uniq), "pos", len(pos), "neg", len(neg))

    for sp in ("train", "val", "test"):
        part = [r for r in out if r["split"] == sp]
        rng.shuffle(part)
        with open(OUT / f"drunk_{sp}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        c = Counter((r["source"], r["label"]) for r in part)
        kw = Counter((r["label"], r["booze_word"]) for r in part)
        print(sp, len(part), dict(c), "booze-word share pos/neg:",
              round(kw[(1, True)] / max(1, kw[(1, True)] + kw[(1, False)]), 2),
              round(kw[(0, True)] / max(1, kw[(0, True)] + kw[(0, False)]), 2))

    # ---- vibes from GoEmotions ----
    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    names = ds["train"].features["labels"].feature.names
    for sp, hf in (("train", "train"), ("val", "validation"), ("test", "test")):
        n = 0
        with open(OUT / f"vibe_{sp}.jsonl", "w", encoding="utf-8") as f:
            for ex in ds[hf]:
                v = sorted({GOEMO_TO_VIBE[names[i]] for i in ex["labels"] if names[i] in GOEMO_TO_VIBE})
                if not v:
                    continue
                f.write(json.dumps({"text": ex["text"], "vibes": v}, ensure_ascii=False) + "\n")
                n += 1
        print("vibe", sp, n)
    json.dump({"vibes": VIBES, "goemotions_to_vibe": GOEMO_TO_VIBE}, open(OUT / "vibes.json", "w"), indent=1)


if __name__ == "__main__":
    main()
