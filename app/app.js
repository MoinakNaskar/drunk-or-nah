import { WordPiece } from "./tokenizer.js";

const $ = (s) => document.querySelector(s);
const SITE = "moinaknaskar.github.io/drunk-or-nah";
// the model lives on Hugging Face; a local copy (app/model/) is used if HF is unreachable or when developing
const MODEL_SOURCES = ["https://huggingface.co/Moinaknaskar/drunk-or-nah/resolve/main/onnx/", "model/"];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));

let session, tok, cfg, BOOZE, game;

// ---------------------------------------------------------------- tiers
const TIERS = [
  { max: 0.2, emoji: "🧊", name: "Stone-cold sober", roasts: [
    "This reads like a LinkedIn post. Loosen up.",
    "Your text has the energy of a calendar invite.",
    "Grammar this clean should be illegal after 11 PM.",
    "Certified sober. Your mom would be proud. Your group chat, bored." ] },
  { max: 0.4, emoji: "🥂", name: "Tipsy", roasts: [
    "Cute. Harmless. Send it.",
    "One drink in and feeling witty. We allow it.",
    "Mild chaos detected. {to} will survive.",
    "Slightly giggly. Hydrate and carry on." ] },
  { max: 0.6, emoji: "🎉", name: "Main character energy", roasts: [
    "You're one 'I love you guys' away from a group-chat screenshot.",
    "This text has a soundtrack and it's playing too loud.",
    "Bold of you to text {to} like that. Bold.",
    "The vibes are immaculate. The judgment is not." ] },
  { max: 0.8, emoji: "💀", name: "3 AM ex-texter", roasts: [
    "Put. The phone. Down.",
    "{to} is going to screenshot this. You know that, right?",
    "This is how 'we need to talk' starts. Don't.",
    "Your thumbs are drunk. Your heart is drunker. Bin it." ] },
  { max: 1.01, emoji: "🌀", name: "Absolutely gone", roasts: [
    "Even autocorrect gave up on you.",
    "This isn't a text, it's a cry for pizza.",
    "Hand the phone to your most sober friend. Now.",
    "Scientists will study this message." ] },
];
const VIBE_EMOJI = { sad: "😭", salty: "😤", clingy: "🥺", hype: "🥳", confused: "😵‍💫", nervous: "😬", chill: "😐" };

// ---------------------------------------------------------------- load
async function load() {
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  const local = new URLSearchParams(location.search).has("local") || ["localhost", "127.0.0.1"].includes(location.hostname);
  const sources = local ? [...MODEL_SOURCES].reverse() : MODEL_SOURCES;
  game = await fetch("game.json").then((r) => r.json());
  let err;
  for (const src of sources) {
    try {
      const [c, v] = await Promise.all([
        fetch(src + "config.json").then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
        fetch(src + "vocab.txt").then((r) => { if (!r.ok) throw new Error(r.status); return r.text(); }),
      ]);
      session = await ort.InferenceSession.create(src + "model.onnx", { executionProviders: ["wasm"] });
      cfg = c; tok = new WordPiece(v);
      break;
    } catch (e) { err = e; console.warn("model source failed:", src, e); }
  }
  if (!session) throw err;
  BOOZE = new RegExp(cfg.booze_regex, "gi");
  $("#go").disabled = false;
  $("#go").textContent = "Breathalyse my text 🍺";
}

const stripBooze = (t) => t.replace(BOOZE, " ").replace(/\s+/g, " ").trim();
const sig = (x) => 1 / (1 + Math.exp(-x));

async function infer(texts) {
  const out = { drunk: [], vibes: [] };
  for (let i = 0; i < texts.length; i += 32) {
    const chunk = texts.slice(i, i + 32).map((t) => t || ".");
    const { ids, mask, B, T } = tok.batch(chunk, cfg.max_len);
    const r = await session.run({
      input_ids: new ort.Tensor("int64", ids, [B, T]),
      attention_mask: new ort.Tensor("int64", mask, [B, T]),
    });
    const d = r.drunk_logit.data, v = r.vibe_logits.data, K = cfg.vibes.length;
    for (let b = 0; b < B; b++) {
      out.drunk.push(sig(d[b]));
      out.vibes.push(Array.from(v.slice(b * K, b * K + K), sig));
    }
  }
  return out;
}

// raw model prob -> 0..1 "drunk vibes", anchored on how real sober and drunk test texts score
function calibrate(p) {
  const s = cfg.drunk_scores;
  const pts = [[0, 0], [s.neg_pct["50"], 0.1], [s.neg_pct["75"], 0.22], [s.neg_pct["90"], 0.45], [s.pos_pct["50"], 0.85], [s.pos_pct["75"], 0.93], [1, 1]]
    .sort((a, b) => a[0] - b[0]);
  for (let i = 1; i < pts.length; i++) {
    if (p <= pts[i][0]) {
      const [x0, y0] = pts[i - 1], [x1, y1] = pts[i];
      return y0 + (y1 - y0) * ((p - x0) / Math.max(1e-6, x1 - x0));
    }
  }
  return 1;
}

// ---------------------------------------------------------------- thumb chaos (rules, not AI)
const NO_APOS = /\b(im|dont|cant|wont|youre|ive|didnt|isnt|thats|whats|ur|u|r|rly|pls|plz|bc|cuz|wanna|gonna|lol|omg|lmao|af)\b/gi;
function thumbChaos(t) {
  const words = t.match(/[A-Za-z']+/g) || [];
  if (!words.length) return 0;
  const letters = t.replace(/[^A-Za-z]/g, "");
  const caps = letters.length > 8 ? (letters.replace(/[^A-Z]/g, "").length / letters.length) : 0;
  const stretch = (t.match(/([a-z])\1{2,}/gi) || []).length;
  const punct = (t.match(/[!?]{2,}/g) || []).length;
  const slang = (t.match(NO_APOS) || []).length;
  const emoji = (t.match(/\p{Extended_Pictographic}/gu) || []).length;
  const unknown = words.filter((w) => w.length >= 4 && !tok.hasWord(w.replace(/'/g, "")) && !/^[A-Z]/.test(w)).length;
  const score =
    1.1 * clamp((caps - 0.3) / 0.5) +
    0.25 * Math.min(stretch, 3) +
    0.15 * Math.min(punct, 3) +
    0.12 * Math.min(slang, 4) +
    0.06 * Math.min(emoji, 5) +
    1.6 * (unknown / words.length);
  return clamp(score);
}

// ---------------------------------------------------------------- drunkify
function rng(seed) {
  return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const SWAPS = [[/\byou\b/gi, "u"], [/\byour\b/gi, "ur"], [/\byou're\b/gi, "ur"], [/\bI'm\b/g, "im"], [/\bdon't\b/gi, "dont"],
  [/\bcan't\b/gi, "cant"], [/\breally\b/gi, "rly"], [/\bplease\b/gi, "pls"], [/\bbecause\b/gi, "bc"], [/\bare\b/gi, "r"]];
function drunkify(text, level) {
  if (level <= 0) return text;
  const L = level / 100, r = rng(level * 7919 + text.length);
  let t = text;
  for (const [re, s] of SWAPS) if (r() < L * 1.4) t = t.replace(re, s);
  if (L > 0.3) t = t.replace(/[.,]$/, "");
  const words = t.split(" ").map((w) => {
    let out = w;
    if (out.length > 2 && /[aeiouy]$/i.test(out) && r() < L * 0.25) out += out.slice(-1).repeat(2 + Math.floor(r() * 3));
    const chars = Array.from(out);
    for (let i = 0; i < chars.length - 1; i++) {
      if (/[a-z]/i.test(chars[i]) && r() < L * 0.07) {
        const k = r();
        if (k < 0.45) [chars[i], chars[i + 1]] = [chars[i + 1], chars[i]];
        else if (k < 0.75) chars.splice(i, 0, chars[i]);
        else chars.splice(i, 1);
      }
    }
    out = chars.join("");
    if (L > 0.55 && r() < (L - 0.5) * 0.5) out = out.toUpperCase();
    return out;
  });
  t = words.join(" ");
  if (L > 0.45) t += " " + "!".repeat(1 + Math.floor(L * 3));
  if (L > 0.6) t += " " + ["😭😭", "🥺", "lol", "🍕🍕", "❤️❤️❤️", "omg"][Math.floor(r() * 6)];
  if (L > 0.8) t = t.replace(/\b(love|miss|sorry)\b/gi, (m) => m + " " + m);
  return t;
}

// ---------------------------------------------------------------- analyse
let base = "";
let last = null;
let busy = false;

async function analyse({ quiet = false } = {}) {
  const text = $("#msg").value.trim();
  if (!text) { toast("Type something first 👀"); return; }
  if (busy) return;
  busy = true;
  const masked = stripBooze(text);
  const snitchHits = text.match(BOOZE) || [];
  const confessed = /\b(i'?m|im|i am|am i|so|super|very|bit|little)\s+(so\s+)?(drunk|wasted|hammered|tipsy|smashed|lit)\b/i.test(text);
  const snitch = clamp(snitchHits.length * 0.35 + (confessed ? 0.65 : 0));

  // occlusion: drop each word, see how the AI score moves
  const tokens = text.split(/(\s+)/);
  const wordIdx = tokens.map((w, i) => (/\S/.test(w) ? i : -1)).filter((i) => i >= 0).slice(0, 40);
  const variants = wordIdx.map((i) => stripBooze(tokens.filter((_, j) => j !== i).join("")));
  const r = await infer([masked, text, ...variants]);
  const pAi = r.drunk[0];
  const ai = calibrate(pAi);
  const vibes = r.vibes[1];
  const deltas = new Map(wordIdx.map((i, k) => [i, pAi - r.drunk[k + 2]]));
  const thumb = thumbChaos(text);
  // regret risk: sad + clingy vibes, scaled by who it's going to (a rule, not the AI)
  const to = $("#to").value;
  const who = /\bex\b|💔|former/i.test(to) ? 1 : /crush|bae|babe|boo|❤|😍|🥰/i.test(to) ? 0.8 : /boss|prof|teacher|principal|dean|hod|sir|ma.am|mom|dad|mum|maa|papa|family|manager|investor|vc/i.test(to) ? 0.7 : 0.35;
  const vi = (k) => vibes[cfg.vibes.indexOf(k)] || 0;
  const regret = clamp((vi("sad") + vi("clingy") + 0.5 * vi("salty")) * who);

  const total = clamp(1 - (1 - 0.9 * ai) * (1 - 0.6 * thumb) * (1 - 0.5 * snitch) * (1 - 0.5 * regret));
  last = { text, ai, thumb, snitch, regret, total, vibes, tokens, deltas, snitchHits };
  render(last, quiet);
  busy = false;
}

function render(s, quiet) {
  const res = $("#result");
  const first = res.classList.contains("hidden");
  res.classList.remove("hidden");
  const tier = TIERS.find((t) => s.total < t.max);
  const to = ($("#to").value || "they").trim();
  const roast = tier.roasts[Math.floor((s.text.length * 31 + s.total * 1000) % tier.roasts.length)].replaceAll("{to}", to);
  $("#tierEmoji").textContent = tier.emoji;
  $("#tierName").textContent = tier.name;
  $("#roast").textContent = roast;
  countUp($("#bac"), s.total * 0.25);
  const y = 160 - s.total * 135;
  $("#beerRect").setAttribute("y", y + 8);
  $("#foam").setAttribute("y", y);
  bubbles(s.total);
  if (s.total > 0.6 && !quiet) { const m = $(".meter"); m.classList.remove("shake"); void m.offsetWidth; m.classList.add("shake"); }

  const set = (id, v) => { $("#b" + id).style.width = Math.round(v * 100) + "%"; $("#v" + id).textContent = Math.round(v * 100) + "%"; };
  set("Ai", s.ai); set("Thumb", s.thumb); set("Snitch", s.snitch); set("Regret", s.regret);

  // highlights
  const maxd = Math.max(0.02, ...[...s.deltas.values()].map(Math.abs));
  $("#hl").innerHTML = s.tokens.map((w, i) => {
    if (!/\S/.test(w)) return w;
    const esc = w.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
    if (new RegExp(cfg.booze_regex, "i").test(w)) return `<span style="background:rgba(255,197,61,.35)" title="self-snitch">🗣️${esc}</span>`;
    const d = s.deltas.get(i) ?? 0, a = Math.min(0.75, Math.abs(d) / maxd * 0.75);
    if (a < 0.08) return esc;
    const col = d > 0 ? `rgba(255,79,163,${a})` : `rgba(89,195,255,${a})`;
    return `<span style="background:${col}">${esc}</span>`;
  }).join("");

  // vibes
  const order = cfg.vibes.map((v, i) => [v, s.vibes[i]]).sort((a, b) => b[1] - a[1]);
  $("#vibes").innerHTML = order.map(([v, p]) =>
    `<div class="vibe"><span class="e">${VIBE_EMOJI[v]}</span><span>${v}</span><div class="bar"><i style="width:0" data-w="${Math.round(p * 100)}"></i></div><b>${Math.round(p * 100)}%</b></div>`).join("");
  requestAnimationFrame(() => document.querySelectorAll(".vibe .bar i").forEach((i) => (i.style.width = i.dataset.w + "%")));
  if (first && !quiet) res.scrollIntoView({ behavior: "smooth", block: "start" });
}

function countUp(el, target) {
  const start = parseFloat(el.textContent) || 0, t0 = performance.now();
  const step = (now) => {
    const k = clamp((now - t0) / 1200), e = 1 - Math.pow(1 - k, 3);
    el.textContent = (start + (target - start) * e).toFixed(2);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function bubbles(level) {
  const g = $("#bubbles");
  g.innerHTML = "";
  const n = Math.round(level * 14);
  for (let i = 0; i < n; i++) {
    const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    c.setAttribute("cx", 28 + Math.random() * 64);
    c.setAttribute("cy", 150 + Math.random() * 10);
    c.setAttribute("r", 1.5 + Math.random() * 2.5);
    c.setAttribute("class", "bubble");
    c.style.animationDelay = (-Math.random() * 2.6) + "s";
    c.style.animationDuration = (1.8 + Math.random() * 1.6) + "s";
    g.appendChild(c);
  }
}

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("on");
  clearTimeout(toast.h);
  toast.h = setTimeout(() => t.classList.remove("on"), 2200);
}

// ---------------------------------------------------------------- share card
function wrap(ctx, text, maxW) {
  const words = text.split(" "), lines = [];
  let line = "";
  for (const w of words) {
    const test = line ? line + " " + w : w;
    if (ctx.measureText(test).width > maxW && line) { lines.push(line); line = w; } else line = test;
  }
  if (line) lines.push(line);
  return lines;
}

async function shareCard() {
  if (!last) return;
  await document.fonts.ready;
  const c = $("#cardCanvas"), x = c.getContext("2d"), W = 1080, H = 1920;
  const tier = TIERS.find((t) => last.total < t.max);
  const g = x.createLinearGradient(0, 0, W, H);
  g.addColorStop(0, "#2a0f4f"); g.addColorStop(0.55, "#0d0a1a"); g.addColorStop(1, "#4a0f33");
  x.fillStyle = g; x.fillRect(0, 0, W, H);
  x.textAlign = "center"; x.fillStyle = "#f6f1ff";
  x.font = "800 84px 'Bricolage Grotesque', sans-serif";
  x.fillText("Drunk or Nah? 🍻", W / 2, 330);

  // the text bubble, at most 3 lines
  x.font = "500 48px 'Bricolage Grotesque', sans-serif";
  let lines = wrap(x, last.text, 760);
  if (lines.length > 3) { lines = lines.slice(0, 3); lines[2] = lines[2].replace(/\s*\S*$/, "") + "…"; }
  const bt = 400, bh = 70 + lines.length * 60;
  const bg = x.createLinearGradient(140, bt, 940, bt + bh);
  bg.addColorStop(0, "#2b7bff"); bg.addColorStop(1, "#7b5cff");
  x.fillStyle = bg;
  x.beginPath(); x.roundRect(140, bt, 800, bh, [44, 44, 12, 44]); x.fill();
  x.fillStyle = "#fff"; x.textAlign = "left";
  lines.forEach((l, i) => x.fillText(l, 186, bt + 72 + i * 60));

  const y = bt + bh + 50;
  x.textAlign = "center";
  x.font = "170px sans-serif"; x.fillText(tier.emoji, W / 2, y + 160);
  x.fillStyle = "#c6ff3d"; x.font = "600 130px 'JetBrains Mono', monospace";
  x.fillText((last.total * 0.25).toFixed(2), W / 2, y + 310);
  x.fillStyle = "#b5a9d6"; x.font = "500 36px 'JetBrains Mono', monospace"; x.fillText("BAC*", W / 2, y + 360);
  x.fillStyle = "#f6f1ff"; x.font = "800 72px 'Bricolage Grotesque', sans-serif"; x.fillText(tier.name, W / 2, y + 460);
  x.fillStyle = "#ff8cc6"; x.font = "500 44px 'Bricolage Grotesque', sans-serif";
  const rl = wrap(x, $("#roast").textContent, 880).slice(0, 2);
  rl.forEach((l, i) => x.fillText(l, W / 2, y + 530 + i * 56));
  const top = cfg.vibes.map((v, i) => [v, last.vibes[i]]).sort((a, b) => b[1] - a[1])[0];
  x.fillStyle = "#b5a9d6"; x.font = "500 40px 'Bricolage Grotesque', sans-serif";
  x.fillText(`main vibe: ${VIBE_EMOJI[top[0]]} ${top[0]}`, W / 2, Math.min(H - 560, y + 530 + rl.length * 56 + 50));
  dare(x, W, H, "Think you're more sober? 👀");
  await saveCanvas(c);
}

function dare(x, W, H, line) {
  // Instagram covers ~250px at the top and bottom of a story: keep the call to action above that
  x.textAlign = "center";
  x.fillStyle = "#c6ff3d";
  x.beginPath(); x.roundRect(110, H - 520, W - 220, 200, 100); x.fill();
  x.fillStyle = "#111"; x.font = "800 56px 'Bricolage Grotesque', sans-serif";
  x.fillText(line, W / 2, H - 430, W - 320);
  x.font = "600 34px 'JetBrains Mono', monospace";
  x.fillText(SITE, W / 2, H - 368, W - 320);
  x.fillStyle = "#b5a9d6"; x.font = "500 30px 'Bricolage Grotesque', sans-serif";
  x.fillText("*not a real BAC · the AI runs on your phone · don't drink & drive", W / 2, H - 265);
}

async function saveCanvas(c) {
  if (PREVIEW) { const im = new Image(); im.src = c.toDataURL("image/png"); im.className = "preview-card"; document.body.appendChild(im); return; }
  const blob = await new Promise((r) => c.toBlob(r, "image/png"));
  const file = new File([blob], "drunk-or-nah.png", { type: "image/png" });
  if (navigator.canShare?.({ files: [file] })) {
    try { await navigator.share({ files: [file], title: "Drunk or Nah?" }); return; } catch (_) { /* fall through */ }
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "drunk-or-nah.png"; a.click();
  toast("Story card saved 📸");
}

// ---------------------------------------------------------------- game
let G = null;
function newGame() {
  const deck = [...game.pairs].sort(() => Math.random() - 0.5).slice(0, 10);
  G = { deck, i: 0, you: 0, ai: 0 };
  $("#shareScore").classList.add("hidden");
  $("#sYou").textContent = 0; $("#sAi").textContent = 0;
  showRound();
}
function showRound() {
  const p = G.deck[G.i];
  const items = Math.random() < 0.5 ? [["drunk", p.drunk], ["sober", p.sober]] : [["sober", p.sober], ["drunk", p.drunk]];
  $("#rnd").textContent = G.i + 1;
  $("#gameMsg").textContent = "";
  $("#next").classList.add("hidden");
  const box = $("#pair");
  box.innerHTML = "";
  items.forEach(([kind, it]) => {
    const b = document.createElement("button");
    b.className = "bubblebtn";
    b.textContent = it.text;
    b.dataset.kind = kind;
    b.onclick = () => pick(b, items);
    box.appendChild(b);
  });
}
function pick(btn, items) {
  const btns = [...document.querySelectorAll(".bubblebtn")];
  btns.forEach((b) => (b.disabled = true));
  btn.classList.add("picked");
  const aiKind = items[0][1].ai > items[1][1].ai ? items[0][0] : items[1][0];
  btns.forEach((b, k) => {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = (b.dataset.kind === "drunk" ? "🍺 sent drunk" : "🧃 sober") + (items[k][0] === aiKind ? " · 🤖 AI picked this" : "");
    b.appendChild(tag);
    if (b.dataset.kind === "drunk") b.classList.add("drunk");
  });
  const youRight = btn.dataset.kind === "drunk", aiRight = aiKind === "drunk";
  if (youRight) G.you++;
  if (aiRight) G.ai++;
  $("#sYou").textContent = G.you; $("#sAi").textContent = G.ai;
  $("#gameMsg").textContent = youRight && !aiRight ? "You beat the robot this round 😎"
    : !youRight && aiRight ? "The robot got that one 🤖" : youRight ? "You both nailed it 🍻" : "You both got fooled 🙈";
  G.i++;
  const nx = $("#next");
  nx.classList.remove("hidden");
  if (G.i >= G.deck.length) {
    const verdict = G.you > G.ai ? "You out-drank the AI 🏆" : G.you < G.ai ? "The AI knows drunk better than you. Concerning? 🤔" : "Dead heat 🤝";
    $("#gameMsg").textContent = `Final: You ${G.you} - ${G.ai} AI. ${verdict}`;
    nx.textContent = "Play again 🔁";
    $("#shareScore").classList.remove("hidden");
  } else nx.textContent = "Next round →";
}
async function shareScore() {
  await document.fonts.ready;
  const c = $("#cardCanvas"), x = c.getContext("2d"), W = 1080, H = 1920;
  const g = x.createLinearGradient(0, 0, W, H);
  g.addColorStop(0, "#2a0f4f"); g.addColorStop(0.55, "#0d0a1a"); g.addColorStop(1, "#4a0f33");
  x.fillStyle = g; x.fillRect(0, 0, W, H);
  x.textAlign = "center"; x.fillStyle = "#f6f1ff";
  x.font = "800 84px 'Bricolage Grotesque', sans-serif"; x.fillText("Drunk or Nah? 🍻", W / 2, 330);
  x.font = "500 56px 'Bricolage Grotesque', sans-serif"; x.fillStyle = "#b5a9d6";
  x.fillText("Beat the AI: spot the drunk text", W / 2, 420);
  x.font = "220px sans-serif"; x.fillText(G.you > G.ai ? "🏆" : G.you < G.ai ? "🤖" : "🤝", W / 2, 740);
  x.fillStyle = "#c6ff3d"; x.font = "600 180px 'JetBrains Mono', monospace";
  x.fillText(`${G.you}-${G.ai}`, W / 2, 980);
  x.fillStyle = "#b5a9d6"; x.font = "500 44px 'Bricolage Grotesque', sans-serif"; x.fillText("me  vs  the AI", W / 2, 1050);
  x.fillStyle = "#f6f1ff"; x.font = "800 70px 'Bricolage Grotesque', sans-serif";
  const v = G.you > G.ai ? ["I out-drank the AI.", "Can you? 😏"] : G.you < G.ai ? ["The AI knows drunk", "better than me 💀"] : ["Dead heat with", "a robot 🤝"];
  v.forEach((l, i) => x.fillText(l, W / 2, 1190 + i * 86));
  dare(x, W, H, "Beat my score 👉");
  await saveCanvas(c);
}

$("#next").onclick = () => (G.i >= G.deck.length ? newGame() : showRound());

// ---------------------------------------------------------------- wiring
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => { x.classList.toggle("on", x === t); x.setAttribute("aria-selected", x === t); });
  document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("on", p.id === t.dataset.tab));
  if (t.dataset.tab === "game" && !G && game) newGame();
}));
$("#msg").addEventListener("input", () => { base = $("#msg").value; $("#drunkify").value = 0; $("#drunkifyVal").textContent = "0%"; });
document.querySelectorAll(".ex:not(.dice)").forEach((b) => b.addEventListener("click", () => {
  $("#msg").value = base = b.textContent; $("#drunkify").value = 0; $("#drunkifyVal").textContent = "0%";
  if (session) analyse();
}));
let slideTimer;
$("#drunkify").addEventListener("input", (e) => {
  const lv = +e.target.value;
  $("#drunkifyVal").textContent = lv + "%";
  if (!base) base = $("#msg").value;
  $("#msg").value = drunkify(base, lv);
  clearTimeout(slideTimer);
  if (last && session) slideTimer = setTimeout(() => analyse({ quiet: true }), 180);
});
$("#go").onclick = () => analyse();
$("#again").onclick = () => { $("#msg").value = base = ""; $("#result").classList.add("hidden"); last = null; $("#msg").focus(); window.scrollTo({ top: 0, behavior: "smooth" }); };
$("#share").onclick = shareCard;
$("#shareScore").onclick = shareScore;
$("#dice").onclick = () => {
  if (!game) return;
  const p = game.pairs[Math.floor(Math.random() * game.pairs.length)];
  $("#msg").value = base = p.drunk.text.replace(/🤐/g, "").replace(/\s+/g, " ").trim();
  $("#drunkify").value = 0; $("#drunkifyVal").textContent = "0%";
  if (session) analyse();
};
const PH = ["type the text you're about to send…", "u up?", "be honest… what are you about to send 👀", "no judgment. ok, a little judgment."];
let phI = 0;
setInterval(() => { if (!$("#msg").value) $("#msg").placeholder = PH[++phI % PH.length]; }, 2600);
$("#msg").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) analyse(); });

// ?preview renders sample story cards without the model (for screenshots / design checks)
const PREVIEW = new URLSearchParams(location.search).has("preview");
if (PREVIEW) {
  cfg = { vibes: ["sad", "salty", "clingy", "hype", "confused", "nervous", "chill"] };
  const t = $("#msg").value = "heyyy r u up?? i rly think we never got closure and i miss ur dog sooo much 😭😭";
  last = { text: t, total: 0.71, ai: 0.66, thumb: 0.58, snitch: 0, regret: 0.8, vibes: [0.71, 0.05, 0.62, 0.08, 0.1, 0.12, 0.03] };
  $("#roast").textContent = "my ex 💔 is going to screenshot this. You know that, right?";
  G = { you: 7, ai: 5 };
  // ?preview=result&d={json} renders a card from a real result (text, total, roast, vibes, you, ai)
  const d = new URLSearchParams(location.search).get("d");
  if (d) {
    const o = JSON.parse(d);
    if (o.text) $("#msg").value = last.text = o.text;
    if (o.total != null) last.total = o.total;
    if (o.vibes) last.vibes = o.vibes;
    if (o.roast) $("#roast").textContent = o.roast;
    if (o.you != null) G = { you: o.you, ai: o.ai };
  }
  const which = new URLSearchParams(location.search).get("preview");
  if (which) document.body.classList.add("preview-only");
  document.fonts.ready.then(async () => {
    if (which !== "score") await shareCard();
    if (which !== "result") await shareScore();
  });
} else load().then(() => {
  // ?t=<text>&to=<who> pre-fills the box and checks it right away (handy for sharing a link)
  const q = new URLSearchParams(location.search);
  if (q.get("t")) {
    $("#msg").value = q.get("t");
    if (q.get("to")) $("#to").value = q.get("to");
    analyse();
  }
}).catch((e) => { console.error(e); $("#go").textContent = "Couldn't load the model 😵"; });
