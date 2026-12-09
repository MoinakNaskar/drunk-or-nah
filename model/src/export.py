"""Export the shipped model for the browser app (app/model/) and build the Beat-the-AI deck.

app/model/model.onnx   int8-quantised encoder + both heads (logits)
app/model/vocab.txt    WordPiece vocab (the app has its own tiny tokenizer)
app/model/config.json  vibes, thresholds, score calibration
app/game.json          real test-set texts (TFLN, never trained on) for the guessing game,
                       alcohol words bleeped, with the model's own score for each
Run from src/: python export.py
"""
import json
import random
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoTokenizer

from build_data import BOOZE, VIBES, strip_booze
from train import DrunkOrNah, load, predict

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs" / "minilm_masked"
WEB = ROOT.parent / "app"
MAX_LEN = 96

# keep the game PG-13: skip texts with these
NSFW = re.compile(
    r"\b(sex\w*|fuck\w*|cock\w*|dick\w*|pussy|vag\w*|penis|boob\w*|tits?|cum\w*|porn\w*|naked|nude\w*|orgasm\w*|"
    r"blow ?job|hand ?job|anal|condom\w*|horny|masturbat\w*|strip\w*|slut\w*|whore\w*|bitch\w*|cunt\w*|nigg\w*|"
    r"fag\w*|retard\w*|rape\w*|kill\w*|suicid\w*|die|dead|cocaine|coke|weed|molly|meth|pills?|shit\w*|ass|asshole\w*|"
    r"virgin\w*|hooker\w*|pregnan\w*|abortion|vomit\w*|puk\w*|threw up|throw\w* up|poop\w*|pee\w*|piss\w*|69|"
    r"hook\w* up|banged|bang|bed|lesbian\w*|gay|hoe\w*|thong|bra|nipple\w*|butt\w*|balls?|erect\w*)\b", re.I)


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids, attention_mask)


def main():
    out = WEB / "model"
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(RUN)
    mdl = DrunkOrNah()
    mdl.load_state_dict(torch.load(RUN / "model.pt", map_location="cpu"))
    mdl.eval()
    enc = tok(["im not even that drunk i love u guys"], return_tensors="pt", padding="max_length", max_length=16)
    fp32 = out / "model_fp32.onnx"
    torch.onnx.export(
        Wrap(mdl), (enc["input_ids"], enc["attention_mask"]), fp32,
        input_names=["input_ids", "attention_mask"], output_names=["drunk_logit", "vibe_logits"],
        dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"},
                      "drunk_logit": {0: "b"}, "vibe_logits": {0: "b"}},
        opset_version=17, dynamo=False)
    quantize_dynamic(str(fp32), str(out / "model.onnx"), weight_type=QuantType.QInt8)
    fp32.unlink()
    for f in list(out.glob("*.data")):
        f.unlink()
    vocab = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
    assert [i for _, i in vocab] == list(range(len(vocab)))
    (out / "vocab.txt").write_text("\n".join(w for w, _ in vocab) + "\n", encoding="utf-8")

    # sanity: onnx == torch
    import onnxruntime as ort
    s = ort.InferenceSession(str(out / "model.onnx"))
    texts = ["omg i love you guys so much", "Meeting moved to 3pm, see you there."]
    e = tok(texts, padding=True, return_tensors="np")
    o = s.run(None, {"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)})
    with torch.no_grad():
        t = mdl(torch.tensor(e["input_ids"]), torch.tensor(e["attention_mask"]))
    print("onnx vs torch drunk prob:", 1 / (1 + np.exp(-o[0])), torch.sigmoid(t[0]).numpy())

    res = json.load(open(ROOT / "results" / "results.json"))
    cfg = {"vibes": VIBES, "max_len": MAX_LEN, "vibe_thresholds": res["vibe_thresholds"],
           "drunk_scores": res["shipped_scores_test"], "booze_regex": BOOZE.pattern}
    json.dump(cfg, open(out / "config.json", "w"), indent=1)

    # ---- Beat the AI deck: TFLN test texts only ----
    te = [r for r in load("drunk_test.jsonl") if r["source"] == "tfln"]
    te = [r for r in te if not NSFW.search(r["text"]) and 15 <= len(r["text"]) <= 220]
    p, _ = predict(mdl, tok, [strip_booze(r["text"]) for r in te], "cpu")
    bleep = lambda t: re.sub(r"\s+", " ", BOOZE.sub("🤐", t)).strip()
    drunk = [{"text": bleep(r["text"]), "ai": round(float(q), 3)} for r, q in zip(te, p) if r["label"] == 1]
    sober = [{"text": bleep(r["text"]), "ai": round(float(q), 3)} for r, q in zip(te, p) if r["label"] == 0]
    random.Random(1).shuffle(drunk)
    random.Random(2).shuffle(sober)
    # every drunk text names alcohol, so pair them only with sober texts that also do:
    # both bubbles then carry a 🤐 and it is not a giveaway
    drunk = [d for d in drunk if "🤐" in d["text"]]
    sober_pick = [s for s in sober if "🤐" in s["text"]]
    k = min(len(drunk), len(sober_pick))
    pairs = [{"drunk": d, "sober": s} for d, s in zip(drunk[:k], sober_pick)]
    json.dump({"pairs": pairs, "note": "Real texts from the TFLN test split (never trained on). Alcohol words replaced by 🤐."},
              open(WEB / "game.json", "w"), indent=1, ensure_ascii=False)
    print("game pairs", len(pairs), "AI accuracy on pairs", np.mean([p["drunk"]["ai"] > p["sober"]["ai"] for p in pairs]))
    print("size MB", (out / "model.onnx").stat().st_size / 1e6)


if __name__ == "__main__":
    main()
