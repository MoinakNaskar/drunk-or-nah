# Drunk or Nah? 🍻

**Paste the text you're about to send. A tiny AI tells you if it reads drunk, then roasts you.**

👉 **Try it: [moinaknaskar.github.io/drunk-or-nah](https://moinaknaskar.github.io/drunk-or-nah)** · Model: [🤗 Moinaknaskar/drunk-or-nah](https://huggingface.co/Moinaknaskar/drunk-or-nah)

<p align="center">
  <img src="assets/story-sample-result.png" width="260" alt="Story card: 3 AM ex-texter, 0.18 BAC">
  &nbsp;&nbsp;
  <img src="assets/story-sample-score.png" width="260" alt="Story card: I beat the AI 7-5">
</p>

- 🍺 **Breathalyse a text.** A beer glass fills up, you get a fake BAC and one of five tiers, from 🧊 *Stone-cold sober* to 🌀 *Absolutely gone*, with a roast.
- 🔴 **See what gave you away.** The words that pushed the AI's score up are highlighted.
- 😭 **Vibe check.** Sad, salty, clingy, hype, confused, nervous or chill.
- 🥴 **Drunkify slider.** Drag it and watch your sober text fall apart while the meter climbs.
- 🤖 **Beat the AI.** Two real texts, one sent drunk. You and the model both guess. Ten rounds.
- 📸 **Story cards** sized for Instagram, with a dare for your friends.

Everything runs **in your browser**. The model (23 MB) downloads once and nothing you type leaves your phone.

## How the score works

The AI is one part of the score. The rest is a few honest rules, each shown as its own bar:

| Bar | What it is |
|---|---|
| 🤖 **Drunk vibes** | The trained model. Does this read like a drunk text? |
| 👍 **Thumb chaos** | Rules: typos (words not in the vocabulary), CAPS, sooo-stretched letters, !!!, slang, emoji |
| 💔 **Regret risk** | The model's sad + clingy vibes, scaled by who it's to ("my ex 💔" counts most) |
| 🗣️ **Self-snitching** | Rules: you literally wrote "drunk", "tequila", "I'm wasted"… |

The fake BAC is `0.25 × (1 − (1 − 0.9·AI)(1 − 0.6·thumb)(1 − 0.5·regret)(1 − 0.5·snitch))`. It's for laughs. **It is not a real BAC.** Please don't use it to decide whether you can drive.

## The model

One small encoder ([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), 22M parameters) with two heads, fine-tuned together on my 16 GB M2 MacBook:

- **Drunk head** (1 output), trained on 137k texts from [DRUNKTEXT](https://github.com/unswnlp/drunk-llm-vulnerabilities).
- **Vibe head** (7 outputs), trained on 41k Reddit comments from [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions), labelled by people, with 27 emotions grouped into 7 vibes.

It's exported to ONNX, int8-quantised (23 MB) and run with onnxruntime-web, using a 70-line WordPiece tokenizer written for this app.

### The data, and the catch

DRUNKTEXT (Shetty, Joshi & Kanhere, INLG 2026) has 63k drunk texts from two sources: **Texts From Last Night** (TFLN, 80k short texts) and **r/drunk** (715k posts and comments, 2012-2018). I used the *rest* of those same two corpora as the "not drunk" side. Every source has the same 1:4 drunk-to-not ratio, so the model can't win by spotting Reddit vs SMS style.

**The catch: every single drunk text in DRUNKTEXT names alcohol.** "Drunk", "beer", "shots", "hungover"… A simple "does it mention alcohol?" rule already scores 0.92 AUC on the texts. Trained as-is, a model would just be a keyword search. So the drunk head **never sees alcohol words**: about 60 alcohol word patterns are removed from every training text (half the time deleted, half the time swapped for a random everyday word, so the gap isn't a clue). The app removes them too before asking the model, and handles them separately with the 🗣️ self-snitching bar.

### Results

On the held-out test set (DRUNKTEXT's own held-out file plus unseen negatives: 3,207 drunk and 12,828 not), as AUC (1.0 = perfect, 0.5 = coin flip):

| Model | Sees alcohol words? | AUC on texts (TFLN) | AUC on r/drunk |
|---|---|---|---|
| Keyword rule: "mentions alcohol" | yes | 0.92 | 0.82 |
| TF-IDF + logistic regression | yes | 0.98 | 0.94 |
| TF-IDF + logistic regression | **no** | 0.81 | 0.83 |
| **MiniLM (shipped)** | **no** | **0.92** [0.90, 0.94] | **0.92** |

- Without a single alcohol word, the model matches the keyword rule that *does* see them, and beats the bag-of-words model trained the same way by 0.11 AUC. It picks up the rest of the drunk-text vibe: late nights, regret, "I love you guys", losing your shoes.
- **Typos barely move it** (+0.07 on average when 8% of letters on sober texts get scrambled). That's why typos get their own 👍 bar instead of pretending the AI caught them.
- **Vibe head**: macro F1 0.62 over the 7 vibes on GoEmotions test (hype 0.82, chill 0.70, clingy 0.67, salty 0.59, confused 0.58, sad 0.57, nervous 0.43). Thresholds were picked on validation only.
- **Beat the AI deck**: 105 pairs of real TFLN test texts the model never trained on, kept PG-13, with alcohol words 🤐'd on *both* sides. The model picks the drunk one 88% of the time. Good luck.

Full numbers are in [model/results/results.json](model/results/results.json).

### What it can't do (please read before you get mad at it)

- **It has no idea how drunk you are.** The labels come from the DRUNKTEXT pipeline: a classifier seeded with 288 hand-picked TFLN texts, then run over the two corpora. Nobody was breathalysed. "Drunk" here means *reads like the texts people post about being drunk*.
- **Its idea of drunk is 2010s American.** TFLN and r/drunk are mostly US, English and over a decade old. Hinglish, other slang and other languages will confuse it.
- **Short texts are hard.** "u up?" gives it almost nothing to go on.
- **Training stopped early.** The run was planned for 2 epochs. The Mac session ended at about step 4,400 of 4,916, and the shipped checkpoint is the best validation one, from step 3,687 (about 1.5 epochs).
- The fake BAC, the tiers and the rule bars are game design, not science.

## Run it yourself

The app is a static site with no build step:

```bash
cd app && python3 -m http.server 8000   # open http://localhost:8000
```

Train from scratch (about 1.5 hours on an M2):

```bash
python3 -m venv .venv && .venv/bin/pip install -r model/requirements.txt
model/data_src/fetch.sh                      # DRUNKTEXT + source corpora (~70 MB)
cd model/src
../../.venv/bin/python build_data.py         # -> model/data/*.jsonl (also downloads GoEmotions)
../../.venv/bin/python train.py --epochs 2   # -> model/runs/minilm_masked/
../../.venv/bin/python evaluate.py           # -> model/results/results.json
../../.venv/bin/python export.py             # -> app/model/ + app/game.json
```

```
app/     the website (GitHub Pages serves this folder)
model/   data building, training, evaluation, export
assets/  story card samples
```

## Come build with me 🤝

This started as a joke about 2 AM texts. It gets better with more people, and **you don't need to know ML** to help:

- 🔥 **Add a roast**: one line in `app/app.js`, and your joke goes live for everyone
- 🌶️ **Teach it your slang**: Hinglish, Aussie, Gen Alpha, whatever you text in
- 🇮🇳 **Hinglish drunk texts**: the dataset this model really needs. Got ideas on how to collect it ethically? Let's talk
- 🎙️ **Drunk voice notes**: the speech version
- 🤦 **Break it**: [tell me](../../issues/new/choose) when it gets your text hilariously wrong

### 🏆 Beat my model

Train anything you like, with one rule: **no alcohol words** (run `model/src/evaluate.py` for the official numbers). Beat it, open a PR with your score, and your name goes here.

| # | Who | Model | AUC texts (TFLN) | AUC r/drunk |
|---|---|---|---|---|
| 1 | [@MoinakNaskar](https://github.com/MoinakNaskar) | MiniLM-L6, 1.5 epochs on a MacBook | 0.922 | 0.924 |
| 2 | *you?* | | | |

See [CONTRIBUTING.md](CONTRIBUTING.md). Issues tagged `good first issue` are a 5-minute PR. ⭐ the repo if it roasted you well.

## Credits

- **DRUNKTEXT**: Anudeex Shetty, Aditya Joshi, Salil S. Kanhere. *In Vino Veritas and Vulnerabilities: Examining LLM Safety via Drunk Language Inducement.* INLG 2026. [arXiv:2601.22169](https://arxiv.org/abs/2601.22169), Apache-2.0.
- **GoEmotions**: Demszky et al., ACL 2020. CC BY 4.0.
- **all-MiniLM-L6-v2**: sentence-transformers, Apache-2.0.
- Built with help from Claude (Anthropic).

Code: MIT. Drink water. 💧
