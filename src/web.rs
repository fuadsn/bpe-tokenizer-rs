//! Standalone offline HTML5 interactive token-boundary & compression explorer.
//!
//! Embeds a trained BPE model directly inside a single self-contained HTML file
//! with zero external URLs, fonts, or network dependencies.

use crate::bpe::BpeTokenizer;

/// Renders a complete standalone offline HTML5 interactive tokenizer explorer
/// embedding `tokenizer`.
pub fn render_explorer_html(tokenizer: &BpeTokenizer) -> String {
    let model_json = tokenizer.to_json();
    // Prevent accidental <\/script> breakout inside embedded JSON
    let safe_json = model_json.replace("</", "<\\/");

    let template = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>bpe-tokenizer-rs — Offline Token Explorer</title>
<style>
  :root {
    --bg: #0f1117;
    --panel: #161a23;
    --border: #262c3a;
    --text: #e6eaf2;
    --muted: #8b95a8;
    --accent: #6aa9ff;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.5;
  }
  .wrap {
    max-width: 1080px;
    margin: 0 auto;
    padding: 24px 20px 48px;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 18px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 14px;
  }
  h1 {
    margin: 0;
    font-size: 1.35rem;
    font-weight: 650;
    letter-spacing: -0.01em;
  }
  .badge {
    font-family: var(--mono);
    font-size: 0.8rem;
    color: var(--muted);
    background: var(--panel);
    border: 1px solid var(--border);
    padding: 4px 10px;
    border-radius: 999px;
  }
  .presets {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
  }
  button {
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 11px;
    font-size: 0.84rem;
    cursor: pointer;
  }
  button:hover { border-color: var(--accent); color: var(--accent); }
  textarea {
    width: 100%;
    min-height: 125px;
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    font-family: var(--mono);
    font-size: 0.94rem;
    resize: vertical;
  }
  textarea:focus { outline: none; border-color: var(--accent); }
  .stats {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin: 14px 0;
  }
  .stat {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
  }
  .stat .k { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .stat .v { font-family: var(--mono); font-size: 1.25rem; font-weight: 650; margin-top: 2px; }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
    margin-top: 14px;
  }
  .card h2 {
    margin: 0 0 10px;
    font-size: 0.9rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
  }
  .chips {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    font-family: var(--mono);
    font-size: 0.9rem;
    line-height: 1.65;
  }
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 6px;
    border-radius: 5px;
    border: 1px solid rgba(255,255,255,0.12);
    white-space: pre;
  }
  .chip .tid {
    font-size: 0.72rem;
    opacity: 0.72;
  }
  .chip.special {
    background: rgba(255, 110, 140, 0.25) !important;
    border-color: rgba(255, 110, 140, 0.65);
    font-weight: 600;
  }
  .ids-box {
    font-family: var(--mono);
    font-size: 0.84rem;
    color: #c6d0e3;
    word-break: break-all;
    max-height: 140px;
    overflow: auto;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 0.82rem;
  }
  th, td {
    text-align: left;
    padding: 6px 8px;
    border-bottom: 1px solid var(--border);
  }
  th { color: var(--muted); font-weight: 600; }
  .toggle-row {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 10px;
    font-size: 0.85rem;
    color: var(--muted);
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>bpe-tokenizer-rs · Offline Token Explorer</h1>
    <span class="badge" id="model-meta">loading model…</span>
  </header>

  <div class="presets">
    <button data-preset="code">Rust Code</button>
    <button data-preset="prose">Technical Prose</button>
    <button data-preset="unicode">Emoji + CJK</button>
    <button data-preset="special">Special Tokens</button>
    <button data-preset="clear">Clear</button>
  </div>

  <textarea id="input" spellcheck="false"><|im_start|>fn encode(text: &str) -> Vec<u32> {
    // Byte-level BPE handles UTF-8, numbers 123456, and emojis 🦀 seamlessly!
    println!("Hello, 世界!");
}<|im_end|></textarea>

  <div class="stats">
    <div class="stat"><div class="k">UTF-8 Bytes</div><div class="v" id="s-bytes">0</div></div>
    <div class="stat"><div class="k">Tokens</div><div class="v" id="s-tokens">0</div></div>
    <div class="stat"><div class="k">Bytes / Token</div><div class="v" id="s-ratio">0.00</div></div>
    <div class="stat"><div class="k">Byte Reduction</div><div class="v" id="s-save">0.0%</div></div>
  </div>

  <div class="card">
    <div class="toggle-row">
      <h2 style="margin:0; flex:1;">Token Boundaries</h2>
      <label><input type="checkbox" id="show-ids" checked /> Show IDs</label>
      <label><input type="checkbox" id="show-ws" checked /> Visible whitespace</label>
    </div>
    <div class="chips" id="chips"></div>
  </div>

  <div class="card">
    <h2>Token ID Sequence</h2>
    <div class="ids-box" id="ids-box">[]</div>
  </div>

  <div class="card">
    <h2>Token Inspection (first 64 tokens)</h2>
    <table>
      <thead><tr><th>#</th><th>ID</th><th>Display</th><th>Hex Bytes</th><th>Kind</th></tr></thead>
      <tbody id="inspect-body"></tbody>
    </table>
  </div>
</div>

<script id="bpe-model-data" type="application/json">__MODEL_JSON__<\/script>
<script>
(function() {
  const MODEL = JSON.parse(document.getElementById("bpe-model-data").textContent);
  const encoder = new TextEncoder();
  const decoder = new TextDecoder("utf-8", { fatal: false });

  const vocab = [];
  for (let b = 0; b < 256; b++) vocab.push(new Uint8Array([b]));
  const mergeRanks = new Map();
  for (let rank = 0; rank < MODEL.merges.length; rank++) {
    const [a, b, merged] = MODEL.merges[rank];
    const left = vocab[a], right = vocab[b];
    const comb = new Uint8Array(left.length + right.length);
    comb.set(left, 0);
    comb.set(right, left.length);
    vocab[merged] = comb;
    mergeRanks.set(a + "," + b, [rank, merged]);
  }

  const specialMap = new Map();
  const idToSpecial = new Map();
  const specialEntries = Object.entries(MODEL.special_tokens || {});
  specialEntries.sort((x, y) => x[1] - y[1]);
  for (const [tok, id] of specialEntries) {
    vocab[id] = encoder.encode(tok);
    specialMap.set(tok, id);
    idToSpecial.set(id, tok);
  }
  const specialsLongest = specialEntries.map(e => e[0]).sort((a, b) => b.length - a.length || (a < b ? -1 : 1));

  document.getElementById("model-meta").textContent =
    "vocab " + vocab.length + " · merges " + MODEL.merges.length + " · specials " + specialEntries.length;

  function isLetter(ch) { return /\p{L}/u.test(ch); }
  function isDigit(ch) { return /\p{N}/u.test(ch); }
  function isWs(ch) { return /\s/.test(ch); }

  function matchContraction(str, idx) {
    if (str[idx] !== "'") return 0;
    const two = str.slice(idx + 1, idx + 3).toLowerCase();
    if (two === "re" || two === "ve" || two === "ll") return 3;
    const one = str.slice(idx + 1, idx + 2).toLowerCase();
    if (one === "s" || one === "t" || one === "m" || one === "d") return 2;
    return 0;
  }

  function pretokenize(text) {
    const chars = Array.from(text);
    const n = chars.length;
    const chunks = [];
    let i = 0;
    while (i < n) {
      if (chars[i] === "'") {
        const rest = chars.slice(i, i + 3).join("");
        const cl = matchContraction(rest, 0);
        if (cl > 0) {
          chunks.push(chars.slice(i, i + cl).join(""));
          i += cl;
          continue;
        }
      }
      const first = chars[i];
      if (first === "\n" || first === "\r") {
        let j = i + 1;
        while (j < n && (chars[j] === "\n" || chars[j] === "\r")) j++;
        chunks.push(chars.slice(i, j).join(""));
        i = j;
        continue;
      }
      if (first === " " && i + 1 < n) {
        const nxt = chars[i + 1];
        if (isLetter(nxt)) {
          let j = i + 2;
          while (j < n && isLetter(chars[j])) j++;
          chunks.push(chars.slice(i, j).join(""));
          i = j;
          continue;
        }
        if (!isDigit(nxt) && !isWs(nxt) && nxt !== "'") {
          let j = i + 2;
          while (j < n && !isLetter(chars[j]) && !isDigit(chars[j]) && !isWs(chars[j]) && chars[j] !== "'") j++;
          chunks.push(chars.slice(i, j).join(""));
          i = j;
          continue;
        }
      }
      if (isLetter(first)) {
        let j = i + 1;
        while (j < n && isLetter(chars[j])) j++;
        chunks.push(chars.slice(i, j).join(""));
        i = j;
      } else if (isDigit(first)) {
        let j = i + 1;
        while (j < n && j - i < 3 && isDigit(chars[j])) j++;
        chunks.push(chars.slice(i, j).join(""));
        i = j;
      } else if (isWs(first)) {
        let j = i + 1;
        while (j < n && chars[j] !== "\n" && chars[j] !== "\r" && isWs(chars[j])) {
          if (chars[j] === " " && j + 1 < n && isLetter(chars[j + 1])) break;
          j++;
        }
        chunks.push(chars.slice(i, j).join(""));
        i = j;
      } else {
        let j = i + 1;
        if (first !== "'") {
          while (j < n && !isLetter(chars[j]) && !isDigit(chars[j]) && !isWs(chars[j]) && chars[j] !== "'") j++;
        }
        chunks.push(chars.slice(i, j).join(""));
        i = j;
      }
    }
    return chunks;
  }

  function encodeBytes(bytes) {
    if (bytes.length === 0) return [];
    let ids = Array.from(bytes);
    while (ids.length >= 2) {
      let bestRank = Infinity;
      let bestA = -1, bestB = -1, bestMerged = -1;
      for (let i = 0; i < ids.length - 1; i++) {
        const hit = mergeRanks.get(ids[i] + "," + ids[i + 1]);
        if (hit && hit[0] < bestRank) {
          bestRank = hit[0];
          bestA = ids[i];
          bestB = ids[i + 1];
          bestMerged = hit[1];
        }
      }
      if (bestRank === Infinity) break;
      const next = [];
      for (let i = 0; i < ids.length; ) {
        if (i + 1 < ids.length && ids[i] === bestA && ids[i + 1] === bestB) {
          next.push(bestMerged);
          i += 2;
        } else {
          next.push(ids[i]);
          i += 1;
        }
      }
      ids = next;
    }
    return ids;
  }

  function splitSpecials(text) {
    if (!specialsLongest.length || !text.length) return text.length ? [{ type: "text", val: text }] : [];
    const spans = [];
    let start = 0, i = 0;
    while (i < text.length) {
      let found = null;
      for (const sp of specialsLongest) {
        if (text.startsWith(sp, i)) { found = sp; break; }
      }
      if (found) {
        if (i > start) spans.push({ type: "text", val: text.slice(start, i) });
        spans.push({ type: "special", val: found });
        i += found.length;
        start = i;
      } else {
        i += 1;
      }
    }
    if (start < text.length) spans.push({ type: "text", val: text.slice(start) });
    return spans;
  }

  function encode(text) {
    const out = [];
    for (const sp of splitSpecials(text)) {
      if (sp.type === "special") {
        out.push(specialMap.get(sp.val));
      } else {
        for (const chunk of pretokenize(sp.val)) {
          const ids = encodeBytes(encoder.encode(chunk));
          for (const id of ids) out.push(id);
        }
      }
    }
    return out;
  }

  const PALETTE = [
    "rgba(99, 169, 255, 0.24)",
    "rgba(126, 217, 146, 0.24)",
    "rgba(255, 198, 109, 0.24)",
    "rgba(196, 145, 255, 0.24)",
    "rgba(98, 224, 219, 0.24)",
    "rgba(255, 148, 112, 0.24)"
  ];

  const inputEl = document.getElementById("input");
  const chipsEl = document.getElementById("chips");
  const idsEl = document.getElementById("ids-box");
  const bodyEl = document.getElementById("inspect-body");
  const showIdsEl = document.getElementById("show-ids");
  const showWsEl = document.getElementById("show-ws");

  function fmtVisible(bytes, showWs) {
    let s = decoder.decode(bytes);
    if (showWs) {
      s = s.replace(/ /g, "·").replace(/\n/g, "↵\n").replace(/\t/g, "→");
    }
    return s;
  }

  function fmtHex(bytes) {
    return Array.from(bytes).map(b => b.toString(16).padStart(2, "0")).join(" ");
  }

  function update() {
    const text = inputEl.value;
    const rawBytes = encoder.encode(text);
    const ids = encode(text);
    const nBytes = rawBytes.length;
    const nToks = ids.length;
    const ratio = nToks ? (nBytes / nToks) : 0;
    const save = nBytes ? ((1 - nToks / nBytes) * 100) : 0;

    document.getElementById("s-bytes").textContent = String(nBytes);
    document.getElementById("s-tokens").textContent = String(nToks);
    document.getElementById("s-ratio").textContent = ratio.toFixed(2);
    document.getElementById("s-save").textContent = save.toFixed(1) + "%";
    idsEl.textContent = "[" + ids.join(", ") + "]";

    chipsEl.innerHTML = "";
    bodyEl.innerHTML = "";
    const showIds = showIdsEl.checked;
    const showWs = showWsEl.checked;

    ids.forEach((id, idx) => {
      const bytes = vocab[id] || new Uint8Array();
      const isSp = idToSpecial.has(id);
      const chip = document.createElement("span");
      chip.className = "chip" + (isSp ? " special" : "");
      if (!isSp) chip.style.background = PALETTE[idx % PALETTE.length];
      chip.title = "id=" + id + " bytes=[" + fmtHex(bytes) + "]";
      const lbl = document.createElement("span");
      lbl.textContent = isSp ? idToSpecial.get(id) : fmtVisible(bytes, showWs);
      chip.appendChild(lbl);
      if (showIds) {
        const tid = document.createElement("span");
        tid.className = "tid";
        tid.textContent = "#" + id;
        chip.appendChild(tid);
      }
      chipsEl.appendChild(chip);

      if (idx < 64) {
        const tr = document.createElement("tr");
        const kind = isSp ? "special" : (id < 256 ? "base-byte" : "merged");
        tr.innerHTML = "<td>" + idx + "</td><td>" + id + "</td><td></td><td>" + fmtHex(bytes) + "</td><td>" + kind + "</td>";
        tr.children[2].textContent = isSp ? idToSpecial.get(id) : fmtVisible(bytes, true);
        bodyEl.appendChild(tr);
      }
    });
  }

  const PRESETS = {
    code: "<|im_start|>fn encode(text: &str) -> Vec<u32> {\n    // Byte-level BPE handles UTF-8, numbers 123456, and emojis 🦀 seamlessly!\n    println!(\"Hello, 世界!\");\n}<|im_end|>",
    prose: "Byte-Pair Encoding iteratively merges the most frequent adjacent byte pairs. It's deterministic, lossless on arbitrary UTF-8, and requires zero external dependencies.",
    unicode: "Multilingual check: 日本語のテスト · 한국어 테스트 · العربية · 🦀🚀🔥👨‍👩‍👧‍👦",
    special: "<|im_start|>system\nYou are a concise assistant.<|im_end|>\n<|im_start|>user\nExplain BPE in 2 lines.<|im_end|><|endoftext|>",
    clear: ""
  };

  document.querySelectorAll("button[data-preset]").forEach(btn => {
    btn.addEventListener("click", () => {
      inputEl.value = PRESETS[btn.getAttribute("data-preset")] || "";
      update();
    });
  });

  inputEl.addEventListener("input", update);
  showIdsEl.addEventListener("change", update);
  showWsEl.addEventListener("change", update);
  update();
})();
<\/script>
</body>
</html>
"##;

    template.replace("__MODEL_JSON__", &safe_json)
}
