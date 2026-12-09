// Minimal BERT (uncased) WordPiece tokenizer, enough for all-MiniLM-L6-v2.
export class WordPiece {
  constructor(vocabText) {
    this.vocab = new Map();
    vocabText.split("\n").forEach((w, i) => { if (w) this.vocab.set(w, i); });
    this.cls = this.vocab.get("[CLS]");
    this.sep = this.vocab.get("[SEP]");
    this.unk = this.vocab.get("[UNK]");
    this.pad = this.vocab.get("[PAD]") ?? 0;
  }

  static isPunct(ch) {
    const c = ch.codePointAt(0);
    if ((c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126)) return true;
    return /\p{P}/u.test(ch);
  }

  basic(text) {
    text = text.toLowerCase().normalize("NFD").replace(/\p{Mn}/gu, "");
    const out = [];
    for (const raw of text.split(/\s+/)) {
      let cur = "";
      for (const ch of raw) {
        if (WordPiece.isPunct(ch)) { if (cur) out.push(cur); out.push(ch); cur = ""; }
        else cur += ch;
      }
      if (cur) out.push(cur);
    }
    return out;
  }

  wordpiece(word) {
    const chars = Array.from(word);
    if (chars.length > 100) return [this.unk];
    const ids = [];
    let start = 0;
    while (start < chars.length) {
      let end = chars.length, found = null;
      while (start < end) {
        let sub = chars.slice(start, end).join("");
        if (start > 0) sub = "##" + sub;
        if (this.vocab.has(sub)) { found = this.vocab.get(sub); break; }
        end--;
      }
      if (found === null) return [this.unk];
      ids.push(found);
      start = end;
    }
    return ids;
  }

  hasWord(w) { return this.vocab.has(w.toLowerCase()); }

  encode(text, maxLen = 96) {
    let ids = [];
    for (const w of this.basic(text)) ids.push(...this.wordpiece(w));
    ids = ids.slice(0, maxLen - 2);
    return [this.cls, ...ids, this.sep];
  }

  // batch -> padded BigInt64 tensors data
  batch(texts, maxLen = 96) {
    const enc = texts.map((t) => this.encode(t, maxLen));
    const T = Math.max(...enc.map((e) => e.length));
    const ids = new BigInt64Array(texts.length * T);
    const mask = new BigInt64Array(texts.length * T);
    enc.forEach((e, b) => e.forEach((id, t) => { ids[b * T + t] = BigInt(id); mask[b * T + t] = 1n; }));
    return { ids, mask, B: texts.length, T };
  }
}
