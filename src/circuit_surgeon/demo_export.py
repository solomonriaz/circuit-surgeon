"""Export real trained circuit-surgeon telemetry and weights into a standalone interactive HTML demo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from circuit_surgeon.model import HookedTransformer


def export_interactive_demo(
    model: HookedTransformer,
    train_summary: dict[str, Any],
    report: dict[str, Any],
    out_html: Path | str = "demo/index.html",
) -> Path:
    """Build a self-contained HTML explorer running live Fourier-surgery forward passes in JS."""
    p = int(train_summary["train_cfg"]["p"])
    key_freqs = [int(k) for k in report["key_freqs"]]

    # Round weights to 4 decimal places for compact JSON payload while keeping accuracy exact.
    def arr_list(t: torch.Tensor) -> list[Any]:
        return np.round(t.detach().cpu().float().numpy(), 4).tolist()

    b0 = model.blocks[0]
    payload = {
        "p": p,
        "key_freqs": key_freqs,
        "param_count": train_summary["param_count"],
        "history": train_summary["history"],
        "progress_measures": train_summary["progress_measures"],
        "spectrum_snapshots": [
            {
                "epoch": s["epoch"],
                "train_acc": round(s["train_acc"], 4),
                "val_acc": round(s["val_acc"], 4),
                "energies": [round(float(v), 4) for v in s["energies"]],
            }
            for s in train_summary["spectrum_snapshots"]
        ],
        "sae_topk": report["sae_topk_sweep"],
        "sae_l1": report["sae_l1_sweep"],
        "top_sae_features": report["top_sae_features"][:10],
        "head_ablation": report["head_ablation"],
        "head_patching": report["head_patching"],
        "control_ablation": report["control_ablation"],
        "weights": {
            "d_model": model.cfg.d_model,
            "n_heads": model.cfg.n_heads,
            "d_head": model.cfg.d_model // model.cfg.n_heads,
            "d_mlp": model.cfg.d_mlp,
            "W_E": arr_list(model.W_E),
            "W_pos": arr_list(model.W_pos),
            "W_Q": arr_list(b0.attn.W_Q),
            "W_K": arr_list(b0.attn.W_K),
            "W_V": arr_list(b0.attn.W_V),
            "W_O": arr_list(b0.attn.W_O),
            "W_in": arr_list(b0.mlp.W_in),
            "b_in": arr_list(b0.mlp.b_in),
            "W_out": arr_list(b0.mlp.W_out),
            "b_out": arr_list(b0.mlp.b_out),
            "W_U": arr_list(model.W_U),
        },
    }

    data_json = json.dumps(payload, separators=(",", ":"))
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>circuit-surgeon — Interactive Mechanistic Interpretability Explorer</title>
<style>
  :root {{
    --bg:#0b0f14; --panel:#131a23; --border:#253041; --text:#e6edf3;
    --muted:#8b949e; --cyan:#39d0d8; --coral:#f778ba; --amber:#f0a500;
    --green:#3fb950; --red:#ff6b6b; --violet:#a371f7;
  }}
  * {{ box-sizing:border-box; }}
  body {{
    margin:0; font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
    background:var(--bg); color:var(--text); line-height:1.45;
  }}
  header {{
    padding:20px 28px; border-bottom:1px solid var(--border);
    display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px;
  }}
  h1 {{ margin:0; font-size:22px; letter-spacing:-0.02em; }}
  h1 span {{ color:var(--cyan); }}
  .subtitle {{ color:var(--muted); font-size:13px; margin-top:4px; }}
  .badges {{ display:flex; gap:8px; flex-wrap:wrap; }}
  .badge {{
    background:var(--panel); border:1px solid var(--border); border-radius:999px;
    padding:4px 11px; font-size:12px; color:var(--muted);
  }}
  .badge b {{ color:var(--text); }}
  main {{ max-width:1320px; margin:0 auto; padding:22px 28px 40px; display:grid; gap:18px; }}
  .grid-2 {{ display:grid; grid-template-columns:1.25fr 1fr; gap:18px; }}
  .grid-3 {{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; }}
  @media (max-width:960px) {{ .grid-2,.grid-3 {{ grid-template-columns:1fr; }} }}
  .card {{
    background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:18px;
  }}
  .card h2 {{ margin:0 0 6px; font-size:15px; display:flex; justify-content:space-between; align-items:center; }}
  .card p.hint {{ margin:0 0 12px; font-size:12px; color:var(--muted); }}
  canvas {{ width:100%; display:block; border-radius:8px; background:#0d131b; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:12px; align-items:center; margin-top:12px; }}
  label {{ font-size:12px; color:var(--muted); display:flex; align-items:center; gap:8px; }}
  input[type=range] {{ accent-color:var(--cyan); }}
  input[type=number] {{
    width:64px; background:#0b0f14; color:var(--text); border:1px solid var(--border);
    border-radius:6px; padding:5px 8px; font-size:13px;
  }}
  .freq-pills {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }}
  .pill {{
    cursor:pointer; border:1px solid var(--border); border-radius:8px; padding:6px 11px;
    font-size:12px; font-weight:600; background:#0b0f14; color:var(--coral); transition:all 0.15s;
  }}
  .pill.active {{ background:rgba(247,120,186,0.16); border-color:var(--coral); }}
  .pill.ablated {{ background:rgba(255,107,107,0.12); border-color:var(--red); color:var(--muted); text-decoration:line-through; }}
  button {{
    background:#1e293b; color:var(--text); border:1px solid var(--border);
    border-radius:7px; padding:6px 12px; font-size:12px; cursor:pointer;
  }}
  button:hover {{ border-color:var(--cyan); }}
  .stat-row {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-top:12px; }}
  .stat {{ background:#0b0f14; border:1px solid var(--border); border-radius:8px; padding:10px; }}
  .stat .k {{ font-size:11px; color:var(--muted); }}
  .stat .v {{ font-size:18px; font-weight:700; margin-top:2px; font-variant-numeric:tabular-nums; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th,td {{ padding:6px 8px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; }}
  code {{ color:var(--cyan); font-size:11px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1><span>circuit-surgeon</span> Interactive Explorer</h1>
    <div class="subtitle">Real trained PyTorch weights running live in-browser with Fourier weight surgery &amp; phase-shift steering</div>
  </div>
  <div class="badges" id="headerBadges"></div>
</header>
<main>
  <div class="grid-2">
    <section class="card">
      <h2>Live Grokking Timeline &amp; Spectral Emergence <span id="epochBadge" style="color:var(--amber);font-size:12px;"></span></h2>
      <p class="hint">Scrub across training epochs to watch the Transformer jump from memorization to a sparse Fourier addition circuit.</p>
      <canvas id="specCanvas" width="700" height="230"></canvas>
      <div class="controls">
        <button id="playBtn">Play Grokking</button>
        <label style="flex:1">Epoch
          <input id="epochSlider" type="range" min="0" max="1" step="1" style="flex:1" />
        </label>
      </div>
    </section>

    <section class="card">
      <h2>Causal Weight Surgery Lab (Live JS Forward Pass)</h2>
      <p class="hint">Toggle discovered key frequencies ON/OFF directly inside <code>W_E</code> and inject a phase shift <code>&Delta;</code> into <code>W_U</code>. Computes real logits on your inputs.</p>
      <div class="freq-pills" id="freqPills"></div>
      <div class="controls">
        <label>a <input id="inA" type="number" min="0" value="17" /></label>
        <label>b <input id="inB" type="number" min="0" value="29" /></label>
        <label>Phase shift &Delta; <input id="shiftSlider" type="range" min="0" max="20" value="0" /> <b id="shiftVal">+0</b></label>
        <button id="resetBtn">Reset</button>
      </div>
      <div class="stat-row">
        <div class="stat"><div class="k">Target (a+b+&Delta;) mod p</div><div class="v" id="stTarget" style="color:var(--green)">-</div></div>
        <div class="stat"><div class="k">Model Prediction</div><div class="v" id="stPred" style="color:var(--cyan)">-</div></div>
        <div class="stat"><div class="k">Top-1 Confidence</div><div class="v" id="stConf">-</div></div>
        <div class="stat"><div class="k">Probe Accuracy (200)</div><div class="v" id="stAcc">-</div></div>
      </div>
      <canvas id="logitCanvas" width="520" height="125" style="margin-top:12px;"></canvas>
    </section>
  </div>

  <div class="grid-3">
    <section class="card">
      <h2>Grokking Curve</h2>
      <canvas id="accCanvas" width="400" height="190"></canvas>
    </section>
    <section class="card">
      <h2>TopK vs L1 SAE Frontier</h2>
      <canvas id="saeCanvas" width="400" height="190"></canvas>
    </section>
    <section class="card">
      <h2>Top Discovered SAE Features</h2>
      <p class="hint">Auto-labeled by max R&sup2; against Fourier harmonics.</p>
      <table id="saeTable">
        <thead><tr><th>Latent</th><th>Dominant Harmonic</th><th>R&sup2;</th><th>Fire %</th></tr></thead>
        <tbody></tbody>
      </table>
    </section>
  </div>
</main>
<script>
const DATA = {data_json};
const p = DATA.p;
const W = DATA.weights;
const keyFreqs = DATA.key_freqs;
const activeFreqs = new Set(keyFreqs);
let currentShift = 0;

// Build orthonormal real DFT matrix [p, p].
function buildDFT(p) {{
  const nF = Math.floor((p - 1) / 2);
  const scale = Math.sqrt(2 / p);
  const F = [];
  F.push(new Float32Array(p).fill(1 / Math.sqrt(p)));
  for (let k = 1; k <= nF; k++) {{
    const rc = new Float32Array(p), rs = new Float32Array(p);
    for (let x = 0; x < p; x++) {{
      const ang = (2 * Math.PI * k * x) / p;
      rc[x] = scale * Math.cos(ang);
      rs[x] = scale * Math.sin(ang);
    }}
    F.push(rc, rs);
  }}
  if (p % 2 === 0) {{
    const r = new Float32Array(p);
    for (let x = 0; x < p; x++) r[x] = Math.cos(Math.PI * x) / Math.sqrt(p);
    F.push(r);
  }}
  return F;
}}
const DFT = buildDFT(p);

// Precompute surgical W_E[:p] and steered W_U.
function getEditedWE() {{
  const D = W.d_model;
  const disabled = keyFreqs.filter(k => !activeFreqs.has(k));
  if (disabled.length === 0) return W.W_E;
  const out = W.W_E.map(r => Float32Array.from(r));
  // Subtract projected disabled frequency planes from rows 0..p-1.
  for (const k of disabled) {{
    const rows = [2 * k - 1, 2 * k];
    for (const ri of rows) {{
      const f = DFT[ri];
      const coeff = new Float32Array(D);
      for (let x = 0; x < p; x++) {{
        const fx = f[x];
        const row = W.W_E[x];
        for (let d = 0; d < D; d++) coeff[d] += fx * row[d];
      }}
      for (let x = 0; x < p; x++) {{
        const fx = f[x];
        for (let d = 0; d < D; d++) out[x][d] -= fx * coeff[d];
      }}
    }}
  }}
  return out;
}}

function getEditedWU(shift) {{
  if (shift === 0) return W.W_U;
  const D = W.d_model;
  const nF = Math.floor((p - 1) / 2);
  const out = W.W_U.map(r => new Float32Array(p));
  for (let d = 0; d < D; d++) {{
    const row = W.W_U[d];
    const c = new Float32Array(p);
    for (let r = 0; r < p; r++) {{
      let s = 0;
      const fr = DFT[r];
      for (let x = 0; x < p; x++) s += row[x] * fr[x];
      c[r] = s;
    }}
    for (let k = 1; k <= nF; k++) {{
      const th = (2 * Math.PI * k * shift) / p;
      const cs = Math.cos(th), sn = Math.sin(th);
      const cc = c[2 * k - 1], ss = c[2 * k];
      c[2 * k - 1] = cs * cc - sn * ss;
      c[2 * k] = sn * cc + cs * ss;
    }}
    for (let x = 0; x < p; x++) {{
      let s = 0;
      for (let r = 0; r < p; r++) s += c[r] * DFT[r][x];
      out[d][x] = s;
    }}
  }}
  return out;
}}

// Exact 1-layer Transformer forward pass for sequence [a, p, b, p+1] -> logits at final '=' position.
function forwardSingle(a, b, WE, WU) {{
  const D = W.d_model, H = W.n_heads, Dh = W.d_head, M = W.d_mlp;
  const toks = [a, p, b, p + 1];
  const x = toks.map((t, pos) => {{
    const v = new Float32Array(D);
    for (let d = 0; d < D; d++) v[d] = WE[t][d] + W.W_pos[pos][d];
    return v;
  }});
  const residMid = Float32Array.from(x[3]);
  const invSqrt = 1 / Math.sqrt(Dh);
  for (let h = 0; h < H; h++) {{
    const q3 = new Float32Array(Dh);
    for (let k = 0; k < Dh; k++) {{
      let s = 0;
      for (let d = 0; d < D; d++) s += x[3][d] * W.W_Q[h][d][k];
      q3[k] = s;
    }}
    const scores = new Float32Array(4);
    let maxS = -1e9;
    for (let pos = 0; pos < 4; pos++) {{
      let sc = 0;
      for (let k = 0; k < Dh; k++) {{
        let kv = 0;
        for (let d = 0; d < D; d++) kv += x[pos][d] * W.W_K[h][d][k];
        sc += q3[k] * kv;
      }}
      scores[pos] = sc * invSqrt;
      if (scores[pos] > maxS) maxS = scores[pos];
    }}
    let denom = 0;
    for (let pos = 0; pos < 4; pos++) {{ scores[pos] = Math.exp(scores[pos] - maxS); denom += scores[pos]; }}
    for (let pos = 0; pos < 4; pos++) scores[pos] /= denom;
    const z = new Float32Array(Dh);
    for (let pos = 0; pos < 4; pos++) {{
      const w = scores[pos];
      for (let k = 0; k < Dh; k++) {{
        let vv = 0;
        for (let d = 0; d < D; d++) vv += x[pos][d] * W.W_V[h][d][k];
        z[k] += w * vv;
      }}
    }}
    for (let d = 0; d < D; d++) {{
      let o = 0;
      for (let k = 0; k < Dh; k++) o += z[k] * W.W_O[h][k][d];
      residMid[d] += o;
    }}
  }}
  const hMlp = new Float32Array(M);
  for (let m = 0; m < M; m++) {{
    let s = W.b_in[m];
    for (let d = 0; d < D; d++) s += residMid[d] * W.W_in[d][m];
    hMlp[m] = s > 0 ? s : 0;
  }}
  const residOut = Float32Array.from(residMid);
  for (let d = 0; d < D; d++) {{
    let s = W.b_out[d];
    for (let m = 0; m < M; m++) s += hMlp[m] * W.W_out[m][d];
    residOut[d] += s;
  }}
  const logits = new Float32Array(p);
  for (let c = 0; c < p; c++) {{
    let s = 0;
    for (let d = 0; d < D; d++) s += residOut[d] * WU[d][c];
    logits[c] = s;
  }}
  return logits;
}}

function softmax(arr) {{
  let mx = -1e9;
  for (const v of arr) if (v > mx) mx = v;
  const out = new Float32Array(arr.length);
  let sm = 0;
  for (let i = 0; i < arr.length; i++) {{ out[i] = Math.exp(arr[i] - mx); sm += out[i]; }}
  for (let i = 0; i < arr.length; i++) out[i] /= sm;
  return out;
}}

// Header badges.
const fin = DATA.history[DATA.history.length - 1];
document.getElementById("headerBadges").innerHTML = `
  <div class="badge">Prime <b>mod ${{p}}</b></div>
  <div class="badge">Params <b>${{(DATA.param_count/1000).toFixed(1)}}K</b></div>
  <div class="badge">Val Acc <b>${{(fin.val_acc*100).toFixed(1)}}%</b></div>
  <div class="badge">Key Freqs <b>${{keyFreqs.join(", ")}}</b></div>`;

// Populate frequency toggles.
const pillsEl = document.getElementById("freqPills");
keyFreqs.forEach(k => {{
  const b = document.createElement("button");
  b.className = "pill active";
  b.textContent = `k = ${{k}} (ON)`;
  b.onclick = () => {{
    if (activeFreqs.has(k)) {{
      activeFreqs.delete(k);
      b.className = "pill ablated";
      b.textContent = `k = ${{k}} (ABLATED)`;
    }} else {{
      activeFreqs.add(k);
      b.className = "pill active";
      b.textContent = `k = ${{k}} (ON)`;
    }}
    updateSurgery();
  }};
  pillsEl.appendChild(b);
}});

document.getElementById("inA").max = p - 1;
document.getElementById("inB").max = p - 1;
document.getElementById("shiftSlider").max = p - 1;

function drawLogits(probs, target, pred) {{
  const cv = document.getElementById("logitCanvas");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  const bw = w / p;
  for (let i = 0; i < p; i++) {{
    const bh = Math.max(2, probs[i] * (h - 24));
    ctx.fillStyle = i === pred ? (pred === target ? "#3fb950" : "#ff6b6b") : (i === target ? "#f0a500" : "#2f3d52");
    ctx.fillRect(i * bw + 1, h - 18 - bh, Math.max(1, bw - 2), bh);
  }}
  ctx.fillStyle = "#8b949e";
  ctx.font = "10px system-ui";
  ctx.fillText("0", 4, h - 4);
  ctx.fillText(`Class c in [0..${{p-1}}] (green=correct pred, red=wrong pred, amber=expected target)`, w * 0.14, h - 4);
}}

// Fixed deterministic probe pairs for fast live accuracy feedback.
const probes = [];
for (let i = 0; i < 200; i++) probes.push([(i * 17 + 3) % p, (i * 29 + 7) % p]);

function updateSurgery() {{
  const a = ((parseInt(document.getElementById("inA").value || "0", 10) % p) + p) % p;
  const b = ((parseInt(document.getElementById("inB").value || "0", 10) % p) + p) % p;
  currentShift = parseInt(document.getElementById("shiftSlider").value, 10);
  document.getElementById("shiftVal").textContent = `+${{currentShift}}`;
  const WE = getEditedWE();
  const WU = getEditedWU(currentShift);
  const logits = forwardSingle(a, b, WE, WU);
  const probs = softmax(logits);
  let pred = 0;
  for (let i = 1; i < p; i++) if (probs[i] > probs[pred]) pred = i;
  const target = (a + b + currentShift) % p;
  document.getElementById("stTarget").textContent = String(target);
  const predEl = document.getElementById("stPred");
  predEl.textContent = String(pred);
  predEl.style.color = pred === target ? "var(--green)" : "var(--red)";
  document.getElementById("stConf").textContent = `${{(probs[pred]*100).toFixed(1)}}%`;
  drawLogits(probs, target, pred);

  let ok = 0;
  for (const [pa, pb] of probes) {{
    const lg = forwardSingle(pa, pb, WE, WU);
    let best = 0;
    for (let i = 1; i < p; i++) if (lg[i] > lg[best]) best = i;
    if (best === (pa + pb + currentShift) % p) ok++;
  }}
  const accEl = document.getElementById("stAcc");
  const pct = (ok / probes.length) * 100;
  accEl.textContent = `${{pct.toFixed(1)}}%`;
  accEl.style.color = pct > 90 ? "var(--green)" : (pct > 30 ? "var(--amber)" : "var(--red)");
}}

["inA", "inB", "shiftSlider"].forEach(id => document.getElementById(id).addEventListener("input", updateSurgery));
document.getElementById("resetBtn").onclick = () => {{
  keyFreqs.forEach(k => activeFreqs.add(k));
  Array.from(pillsEl.children).forEach((el, i) => {{
    el.className = "pill active";
    el.textContent = `k = ${{keyFreqs[i]}} (ON)`;
  }});
  document.getElementById("shiftSlider").value = "0";
  updateSurgery();
}};

// Grokking spectrum scrubber.
const snaps = DATA.spectrum_snapshots;
const slider = document.getElementById("epochSlider");
slider.max = snaps.length - 1;
slider.value = snaps.length - 1;
const maxE = Math.max(...snaps.flatMap(s => s.energies)) * 1.1;

function drawSpectrum(idx) {{
  const s = snaps[idx];
  document.getElementById("epochBadge").textContent =
    `Epoch ${{s.epoch}}  |  Train ${{(s.train_acc*100).toFixed(1)}}%  |  Val ${{(s.val_acc*100).toFixed(1)}}%`;
  const cv = document.getElementById("specCanvas");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  const n = s.energies.length;
  const padL = 36, padB = 26, padT = 12, padR = 10;
  const pw = w - padL - padR, ph = h - padT - padB;
  const bw = pw / n;
  ctx.strokeStyle = "#253041";
  ctx.beginPath(); ctx.moveTo(padL, h - padB); ctx.lineTo(w - padR, h - padB); ctx.stroke();
  for (let i = 0; i < n; i++) {{
    const k = i + 1;
    const bh = (s.energies[i] / maxE) * ph;
    ctx.fillStyle = keyFreqs.includes(k) ? "#f778ba" : "#3a4a63";
    ctx.fillRect(padL + i * bw + 1, h - padB - bh, Math.max(2, bw - 2), bh);
    if (keyFreqs.includes(k)) {{
      ctx.fillStyle = "#f778ba";
      ctx.font = "10px system-ui";
      ctx.fillText(String(k), padL + i * bw + 2, h - padB - bh - 4);
    }}
  }}
  ctx.fillStyle = "#8b949e";
  ctx.font = "11px system-ui";
  ctx.fillText("Embedding W_E Fourier energy by integer frequency k (pink = final discovered key frequencies)", padL, h - 7);
}}
slider.addEventListener("input", () => drawSpectrum(parseInt(slider.value, 10)));
let timer = null;
document.getElementById("playBtn").onclick = () => {{
  if (timer) {{ clearInterval(timer); timer = null; return; }}
  let i = 0;
  slider.value = "0"; drawSpectrum(0);
  timer = setInterval(() => {{
    i++;
    if (i >= snaps.length) {{ clearInterval(timer); timer = null; return; }}
    slider.value = String(i); drawSpectrum(i);
  }}, 180);
}};

// Static curve: Train vs Val accuracy.
function drawAccCurve() {{
  const cv = document.getElementById("accCanvas");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height, padL = 32, padB = 22, padT = 12, padR = 10;
  const maxEp = DATA.history[DATA.history.length - 1].epoch;
  const pw = w - padL - padR, ph = h - padT - padB;
  const plot = (key, col) => {{
    ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath();
    DATA.history.forEach((r, i) => {{
      const x = padL + (r.epoch / maxEp) * pw;
      const y = h - padB - r[key] * ph;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }});
    ctx.stroke();
  }};
  plot("train_acc", "#39d0d8");
  plot("val_acc", "#f778ba");
  ctx.fillStyle = "#39d0d8"; ctx.font = "11px system-ui"; ctx.fillText("Train", padL + 6, 20);
  ctx.fillStyle = "#f778ba"; ctx.fillText("Validation", padL + 46, 20);
  ctx.fillStyle = "#8b949e"; ctx.fillText(`0 -> ${{maxEp}} epochs`, padL, h - 5);
}}

// Static curve: SAE Pareto frontier.
function drawSAE() {{
  const cv = document.getElementById("saeCanvas");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height, padL = 36, padB = 24, padT = 14, padR = 12;
  const all = [...DATA.sae_topk, ...DATA.sae_l1];
  const maxL0 = Math.max(...all.map(r => r.l0)) * 1.1;
  const minF = Math.max(0, Math.min(...all.map(r => r.fve)) - 0.05);
  const pw = w - padL - padR, ph = h - padT - padB;
  const draw = (rows, col) => {{
    const sorted = [...rows].sort((a, b) => a.l0 - b.l0);
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 2.2; ctx.beginPath();
    sorted.forEach((r, i) => {{
      const x = padL + (r.l0 / maxL0) * pw;
      const y = h - padB - ((r.fve - minF) / (1.02 - minF)) * ph;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }});
    ctx.stroke();
    sorted.forEach(r => {{
      const x = padL + (r.l0 / maxL0) * pw;
      const y = h - padB - ((r.fve - minF) / (1.02 - minF)) * ph;
      ctx.beginPath(); ctx.arc(x, y, 3.5, 0, Math.PI * 2); ctx.fill();
    }});
  }};
  draw(DATA.sae_topk, "#39d0d8");
  draw(DATA.sae_l1, "#f0a500");
  ctx.fillStyle = "#39d0d8"; ctx.font = "11px system-ui"; ctx.fillText("TopK (AuxK)", padL + 6, 20);
  ctx.fillStyle = "#f0a500"; ctx.fillText("L1 ReLU", padL + 88, 20);
  ctx.fillStyle = "#8b949e"; ctx.fillText("L0 sparsity (lower is sparser)", padL, h - 5);
}}

// Populate SAE features table.
const tbody = document.querySelector("#saeTable tbody");
DATA.top_sae_features.slice(0, 7).forEach(f => {{
  const tr = document.createElement("tr");
  tr.innerHTML = `<td>#${{f.latent}}</td><td><code>${{f.label}}</code></td><td>${{f.r2.toFixed(3)}}</td><td>${{(f.fire_rate*100).toFixed(1)}}%</td>`;
  tbody.appendChild(tr);
}});

drawSpectrum(snaps.length - 1);
drawAccCurve();
drawSAE();
updateSurgery();
</script>
</body>
</html>
"""
    out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    return out_path
