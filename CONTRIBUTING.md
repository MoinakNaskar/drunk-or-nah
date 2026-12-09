# Come build with me 🍻

This started as a joke about 2 AM texts, and it gets funnier with more people. You don't need to know ML to help.

## Easiest ways in (no ML needed)

- **🔥 Write roasts.** All the roast lines live in `TIERS` at the top of [`app/app.js`](app/app.js). Add yours to any tier. `{to}` is replaced with whoever the text is going to.
- **🌶️ Add slang.** The 👍 thumb-chaos meter knows `ur`, `rly`, `pls`, `bc`… (`NO_APOS` in `app/app.js`). Add yours: Hinglish, Aussie, whatever you text in.
- **💔 Add risky contacts.** The regret meter gets nervous when the text is going to an ex, a crush, a boss, a principal… (search `who` in `app/app.js`).
- **🐛 Break it.** Found a text it gets hilariously wrong? [Open an issue](../../issues/new/choose) with the text and what it said.

## Bigger stuff (ML welcome)

- **🇮🇳 Hinglish / other languages.** The model only knows 2010s American English. Hinglish drunk texts would be a whole new dataset, and probably the best upgrade this project could get.
- **🎙️ Drunk voice notes.** A speech version: "Drunk or Nah?" for voice notes.
- **🧠 A better model.** Beat AUC 0.92 *without* alcohol words (see `model/src/evaluate.py`), then send a PR with your numbers.
- **😂 Sober-up button.** Rewrite a drunk text into a sober one.

## How to run it

```bash
cd app && python3 -m http.server 8000   # open http://localhost:8000
```

No build step and no framework. Edit, refresh, laugh. For model work, see "Run it yourself" in the README.

## House rules

- Keep roasts funny and not cruel. Punch at the text, not at people's looks, identity or real problems.
- Keep the Beat the AI deck PG-13.
- Don't add anything that sends what people type to a server. "Nothing leaves your phone" is a promise.

Open a PR, tag it with an emoji that matches your vibe, and I'll review it 🤝
