# Publishing

Everything below is run by hand from the repo folder. Nothing in this repo pushes or uploads on its own.

```bash
cd acc-repos/drunk-or-nah
```

## 1. Check you are logged in

```bash
gh auth status
hf auth whoami
```

If either says you are not logged in, run `gh auth login` or `hf auth login` (paste a Hugging Face token with write access).

## 2. Model to Hugging Face (do this first: the live app loads the model from here)

`hf/` holds the model card (`README.md`), `onnx/` (what the app uses) and `pytorch/` (full-precision weights):

```bash
hf repo create Moinaknaskar/drunk-or-nah --repo-type model
hf upload Moinaknaskar/drunk-or-nah hf .
```

## 3. Code and app to GitHub

```bash
gh repo create MoinakNaskar/drunk-or-nah --public --source . --push --description "Is your text drunk? A tiny AI that runs in your browser and roasts you 🍻"
```

`.venv/`, the raw and built data, the PyTorch checkpoint and `hf/` are in `.gitignore`. The push holds the code, results, story card samples and `app/`, including a 23 MB copy of the model as a fallback.

## 4. Turn on GitHub Pages

The workflow in `.github/workflows/pages.yml` publishes `app/` on every push to `main` that changes it. Switch Pages to "GitHub Actions" once, then run the workflow:

```bash
gh api -X POST repos/MoinakNaskar/drunk-or-nah/pages -f build_type=workflow
gh workflow run pages.yml
gh run watch
```

## 5. Check

- https://moinaknaskar.github.io/drunk-or-nah : the button changes from "Loading the bartender…" to "Breathalyse my text 🍺". Try it on your phone too.
- https://huggingface.co/Moinaknaskar/drunk-or-nah : the card shows the results table.
- https://github.com/MoinakNaskar/drunk-or-nah : the README shows the two story cards.

## Rebuilding

To rebuild everything from scratch, see "Run it yourself" in the README. After retraining, rerun `export.py`, copy `app/model/*` to `hf/onnx/`, and upload to Hugging Face again. The live app picks up the new model without a redeploy.
