"""
KhetBuddy Irrigation API — Model Comparison Report Generator
=============================================================
Reads ml_model/rf_metrics.json + ml_model/dl_metrics.json and writes
docs/irrigation_model_comparison.html

Run:  python generate_irrigation_report.py
"""

import json, sys, math
from pathlib import Path

RF_METRICS = Path("ml_model/rf_metrics.json")
DL_METRICS = Path("ml_model/dl_metrics.json")
OUT_DIR    = Path("docs")
OUT_PATH   = OUT_DIR / "irrigation_model_comparison.html"


def load(p):
    if not p.exists():
        print(f"  Missing {p} — run the training scripts first."); sys.exit(1)
    return json.loads(p.read_text(encoding="utf-8"))


def badge(val, other, lower_is_better=True):
    if lower_is_better:
        return "🟢" if val < other else ("🔴" if val > other else "🟡")
    return "🟢" if val > other else ("🔴" if val < other else "🟡")


def sparkline_svg(values, color, width=260, height=70):
    if not values: return ""
    mn, mx = min(values), max(values); rng = mx - mn or 1
    pts = [f"{i/(max(len(values)-1,1))*width:.1f},{height-(v-mn)/rng*(height-6)-3:.1f}"
           for i, v in enumerate(values)]
    return (f'<svg width="{width}" height="{height}" style="display:block">'
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2"/></svg>')


def scatter_svg(y_true, y_pred, color, size=240):
    if not y_true: return ""
    mn = min(min(y_true), min(y_pred)); mx = max(max(y_true), max(y_pred))
    rng = mx - mn or 1; pad = 24; inner = size - 2*pad
    def sc(v): return pad + (v - mn)/rng * inner
    circles = "".join(
        f'<circle cx="{sc(yt):.1f}" cy="{size-sc(yp):.1f}" r="3" fill="{color}" opacity="0.65"/>'
        for yt, yp in zip(y_true, y_pred))
    diag  = (f'<line x1="{pad}" y1="{size-pad}" x2="{size-pad}" y2="{pad}"'
             f' stroke="#555" stroke-dasharray="5" stroke-width="1.2"/>')
    axes  = (f'<line x1="{pad}" y1="{size-pad}" x2="{size-pad}" y2="{size-pad}" stroke="#444" stroke-width="1"/>'
             f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{size-pad}" stroke="#444" stroke-width="1"/>')
    return f'<svg width="{size}" height="{size}">{axes}{diag}{circles}</svg>'


def residual_bars_svg(y_true, y_pred, color, width=260, height=90):
    residuals = [yp - yt for yt, yp in zip(y_true, y_pred)]
    mx = max(abs(r) for r in residuals) or 1
    mid = height // 2
    bw  = max(1, width // len(residuals) - 1)
    bars = "".join(
        f'<rect x="{i*(bw+1)}" y="{mid-abs(r)/mx*(mid-4) if r>0 else mid:.1f}"'
        f' width="{bw}" height="{abs(r)/mx*(mid-4):.1f}" fill="{color}" opacity="0.72"/>'
        for i, r in enumerate(residuals))
    base = f'<line x1="0" y1="{mid}" x2="{width}" y2="{mid}" stroke="#666" stroke-width="1"/>'
    return f'<svg width="{width}" height="{height}">{base}{bars}</svg>'


def fi_bars_svg(fi_dict, color, width=300, height=160):
    items = sorted(fi_dict.items(), key=lambda x: x[1], reverse=True)
    if not items: return ""
    bh = 20; gap = 5; mx = items[0][1] or 1; lw = 150
    svgs = []
    for i, (name, val) in enumerate(items):
        bw = (val / mx) * (width - lw - 10)
        y  = i * (bh + gap)
        svgs += [f'<text x="{lw-5}" y="{y+14}" text-anchor="end" font-size="12" fill="#94a3b8">{name}</text>',
                 f'<rect x="{lw}" y="{y+3}" width="{bw:.1f}" height="{bh-6}" rx="3" fill="{color}" opacity="0.85"/>',
                 f'<text x="{lw+bw+5}" y="{y+14}" font-size="10" fill="#64748b">{val:.3f}</text>']
    return f'<svg width="{width}" height="{len(items)*(bh+gap)}">' + "".join(svgs) + '</svg>'


def table_row(metric, rf_val, dl_val, lower_better=True):
    rb = badge(rf_val, dl_val, lower_better)
    db = badge(dl_val, rf_val, lower_better)
    note = "↓ lower is better" if lower_better else "↑ higher is better"
    return (f"<tr><td>{metric}</td>"
            f'<td class="rf">{rb} {rf_val:.4f}</td>'
            f'<td class="dl">{db} {dl_val:.4f}</td>'
            f"<td>{note}</td></tr>")


def main():
    rf = load(RF_METRICS)
    dl = load(DL_METRICS)
    OUT_DIR.mkdir(exist_ok=True)

    rt, dt   = rf["test"],  dl["test"]
    rtr, dtr = rf["train"], dl["train"]

    dl_wins = sum([
        dt["rmse"] < rt["rmse"],
        dt["r2"]   > rt["r2"],
        dt["mape"] < rt["mape"],
        dt["mae"]  < rt["mae"],
    ])
    if dl_wins >= 3:
        winner       = "Deep Learning (MLP)"
        winner_color = "#7c3aed"
        winner_icon  = "🧠"
        reason = ("The MLP with Optuna tuning and 5-fold CV achieves superior generalisation "
                  "on this regression task, capturing non-linear interactions between "
                  "soil moisture, rainfall and crop type. "
                  "<strong>Recommended for production — API is now using the DL model.</strong>")
    elif dl_wins <= 1:
        winner       = "Random Forest"
        winner_color = "#059669"
        winner_icon  = "🌲"
        reason = ("Random Forest outperforms the MLP on this structured tabular dataset. "
                  "Tree-based ensembles handle this regime well without feature scaling. "
                  "<strong>RF remains the active model in the API.</strong>")
    else:
        winner       = "Tie / Context-Dependent"
        winner_color = "#d97706"
        winner_icon  = "⚖️"
        reason = ("Both models perform similarly. RF is deployed for simplicity; "
                  "consider DL if dataset grows beyond 5,000+ rows.")

    dl_history = dl.get("training_history", {})
    bp         = dl.get("best_params", {})
    n_lay      = bp.get("n_layers", "?")
    layers_str = " → ".join(str(bp.get(f"h{i}", "?")) for i in range(n_lay)) if isinstance(n_lay, int) else "?"
    lr_str     = f"{bp['lr']:.2e}" if isinstance(bp.get("lr"), float) else "?"
    wd_str     = f"{bp['wd']:.2e}" if isinstance(bp.get("wd"), float) else "?"
    ns_str     = f"{bp['noise_std']:.4f}" if isinstance(bp.get("noise_std"), float) else "?"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>KhetBuddy Irrigation — Model Comparison Report</title>
<style>
  :root{{
    --bg:#0b1120; --card:#111827; --card2:#1a2236; --border:#1e2d45;
    --rf:#059669; --dl:#7c3aed; --text:#e2e8f0; --muted:#64748b;
    --accent:#f59e0b; --gold:#fbbf24;
  }}
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{background:var(--bg);color:var(--text);
        font-family:'Segoe UI',system-ui,sans-serif;
        padding:28px 32px;line-height:1.65;max-width:1200px;margin:0 auto}}
  h1{{font-size:2.1rem;font-weight:900;
      background:linear-gradient(130deg,var(--rf) 0%,var(--dl) 100%);
      -webkit-background-clip:text;-webkit-text-fill-color:transparent;
      margin-bottom:4px}}
  .subtitle{{color:var(--muted);margin-bottom:36px;font-size:.93rem}}
  .grid2{{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:22px}}
  .grid3{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:20px;margin-bottom:22px}}
  .card{{background:var(--card);border:1px solid var(--border);
         border-radius:16px;padding:24px}}
  .card h2{{font-size:.82rem;font-weight:700;letter-spacing:.1em;
             text-transform:uppercase;color:var(--muted);margin-bottom:18px}}
  .verdict{{border:2px solid {winner_color};background:rgba(0,0,0,.35)}}
  .vtag{{display:inline-block;background:{winner_color};color:#fff;
          border-radius:999px;padding:3px 16px;font-size:.82rem;
          font-weight:700;margin-bottom:12px}}
  .winner{{font-size:1.7rem;font-weight:900;color:{winner_color};margin-bottom:10px}}
  table{{width:100%;border-collapse:collapse;font-size:.89rem}}
  th{{padding:11px 14px;text-align:left;background:#0b1120;color:var(--muted);
      font-size:.76rem;text-transform:uppercase;letter-spacing:.07em;font-weight:600}}
  td{{padding:11px 14px;border-top:1px solid var(--border)}}
  td.rf{{color:var(--rf);font-weight:700}}
  td.dl{{color:var(--dl);font-weight:700}}
  tr:hover td{{background:rgba(255,255,255,.025)}}
  .chip{{display:inline-block;border-radius:6px;padding:2px 11px;
         font-size:.78rem;font-weight:700;margin:2px}}
  .chip-rf{{background:rgba(5,150,105,.18);color:var(--rf)}}
  .chip-dl{{background:rgba(124,58,237,.18);color:var(--dl)}}
  .big{{font-size:2.4rem;font-weight:900;line-height:1.05}}
  .small-label{{font-size:.72rem;color:var(--muted);margin-top:5px}}
  .param-table td{{font-size:.82rem;color:var(--muted)}}
  .param-table td:first-child{{color:var(--text);font-weight:500}}
  .note{{background:rgba(251,191,36,.07);border-left:3px solid var(--gold);
         padding:12px 18px;border-radius:0 10px 10px 0;
         font-size:.84rem;color:#fde68a;margin-top:18px}}
  footer{{text-align:center;color:var(--muted);font-size:.76rem;
          margin-top:44px;padding-top:18px;border-top:1px solid var(--border)}}
  ul.when-list{{padding-left:20px;color:var(--muted);font-size:.87rem;line-height:2.1}}
</style>
</head>
<body>

<h1>💧 KhetBuddy Irrigation — Model Comparison Report</h1>
<p class="subtitle">Random Forest (sklearn) vs Deep Learning MLP (PyTorch + Optuna) &nbsp;•&nbsp;
  Irrigation Need Prediction &nbsp;•&nbsp; Punjab Smart Irrigation API</p>

<!-- VERDICT -->
<div class="card verdict" style="margin-bottom:24px">
  <span class="vtag">⚖️ VERDICT</span>
  <div class="winner">{winner_icon} {winner}</div>
  <p style="color:var(--muted);font-size:.91rem">{reason}</p>
</div>

<!-- KEY METRICS GRID -->
<div class="grid3" style="margin-bottom:24px">
  <div class="card" style="text-align:center">
    <div style="font-size:.72rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:14px">Test RMSE (mm)</div>
    <div style="display:flex;justify-content:space-around;align-items:flex-end">
      <div><div class="big" style="color:var(--rf)">{rt['rmse']:.3f}</div>
           <div class="small-label"><span class="chip chip-rf">Random Forest</span></div></div>
      <div style="color:var(--muted);font-size:1.2rem;align-self:center">vs</div>
      <div><div class="big" style="color:var(--dl)">{dt['rmse']:.3f}</div>
           <div class="small-label"><span class="chip chip-dl">Deep Learning</span></div></div>
    </div>
  </div>
  <div class="card" style="text-align:center">
    <div style="font-size:.72rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:14px">Test R² Score</div>
    <div style="display:flex;justify-content:space-around;align-items:flex-end">
      <div><div class="big" style="color:var(--rf)">{rt['r2']:.4f}</div>
           <div class="small-label"><span class="chip chip-rf">Random Forest</span></div></div>
      <div style="color:var(--muted);font-size:1.2rem;align-self:center">vs</div>
      <div><div class="big" style="color:var(--dl)">{dt['r2']:.4f}</div>
           <div class="small-label"><span class="chip chip-dl">Deep Learning</span></div></div>
    </div>
  </div>
  <div class="card" style="text-align:center">
    <div style="font-size:.72rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:14px">Test MAPE (%)</div>
    <div style="display:flex;justify-content:space-around;align-items:flex-end">
      <div><div class="big" style="color:var(--rf)">{rt['mape']:.2f}</div>
           <div class="small-label"><span class="chip chip-rf">Random Forest</span></div></div>
      <div style="color:var(--muted);font-size:1.2rem;align-self:center">vs</div>
      <div><div class="big" style="color:var(--dl)">{dt['mape']:.2f}</div>
           <div class="small-label"><span class="chip chip-dl">Deep Learning</span></div></div>
    </div>
  </div>
</div>

<!-- FULL TABLE -->
<div class="card" style="margin-bottom:24px">
  <h2>📊 Full Metrics Comparison</h2>
  <table>
    <tr><th>Metric</th><th>🌲 Random Forest</th><th>🧠 Deep Learning MLP</th><th>Note</th></tr>
    {table_row("RMSE — Test (mm)",  rt["rmse"],  dt["rmse"])}
    {table_row("RMSE — Train (mm)", rtr["rmse"], dtr["rmse"])}
    {table_row("R² — Test",         rt["r2"],    dt["r2"],  lower_better=False)}
    {table_row("R² — Train",        rtr["r2"],   dtr["r2"], lower_better=False)}
    {table_row("MAE — Test (mm)",   rt["mae"],   dt["mae"])}
    {table_row("MAPE — Test (%)",   rt["mape"],  dt["mape"])}
    <tr><td>Training Time</td>
        <td class="rf">Seconds (RF fit)</td>
        <td class="dl">{dl.get("training_time_sec","?")}s (incl. Optuna HPO)</td>
        <td>DL includes 40-trial HPO</td></tr>
    <tr><td>Feature Scaling</td>
        <td class="rf">Not required ✅</td>
        <td class="dl">StandardScaler required</td>
        <td>RF more robust to raw features</td></tr>
    <tr><td>Interpretability</td>
        <td class="rf">Feature importance ✅</td>
        <td class="dl">Black-box (limited)</td>
        <td>RF wins for explainability</td></tr>
    <tr><td>Scalability (more data)</td>
        <td class="rf">Moderate</td>
        <td class="dl">Excellent ✅</td>
        <td>DL improves with data volume</td></tr>
  </table>
  <div class="note">🟢 wins this metric &nbsp; 🔴 loses &nbsp; 🟡 tie</div>
</div>

<!-- SCATTER -->
<div class="grid2">
  <div class="card">
    <h2>🌲 RF: Predicted vs Actual</h2>
    <p style="font-size:.78rem;color:var(--muted);margin-bottom:10px">Each dot = one test sample. Diagonal = perfect fit.</p>
    {scatter_svg(rf["test_y_true"], rf["test_y_pred"], "#059669")}
    <p style="font-size:.72rem;color:var(--muted);margin-top:8px">X = Actual (mm) &nbsp;|&nbsp; Y = Predicted (mm)</p>
  </div>
  <div class="card">
    <h2>🧠 DL: Predicted vs Actual</h2>
    <p style="font-size:.78rem;color:var(--muted);margin-bottom:10px">Each dot = one test sample. Diagonal = perfect fit.</p>
    {scatter_svg(dl["test_y_true"], dl["test_y_pred"], "#7c3aed")}
    <p style="font-size:.72rem;color:var(--muted);margin-top:8px">X = Actual (mm) &nbsp;|&nbsp; Y = Predicted (mm)</p>
  </div>
</div>

<!-- RESIDUALS -->
<div class="grid2" style="margin-top:0">
  <div class="card">
    <h2>🌲 RF: Residuals (Prediction Error)</h2>
    <p style="font-size:.78rem;color:var(--muted);margin-bottom:10px">Bar height = error magnitude. Bars above midline = overestimate.</p>
    {residual_bars_svg(rf["test_y_true"], rf["test_y_pred"], "#059669")}
  </div>
  <div class="card">
    <h2>🧠 DL: Residuals (Prediction Error)</h2>
    <p style="font-size:.78rem;color:var(--muted);margin-bottom:10px">Bar height = error magnitude. Bars above midline = overestimate.</p>
    {residual_bars_svg(dl["test_y_true"], dl["test_y_pred"], "#7c3aed")}
  </div>
</div>

<!-- DL TRAINING HISTORY + PARAMS -->
<div class="grid2" style="margin-top:0">
  <div class="card">
    <h2>🧠 DL Training History</h2>
    <p style="font-size:.8rem;color:var(--muted);margin-bottom:8px">Training Loss (HuberLoss) — final model run</p>
    {sparkline_svg(dl_history.get("train_loss",[]), "#7c3aed")}
    <p style="font-size:.8rem;color:var(--muted);margin-top:14px;margin-bottom:8px">Validation RMSE</p>
    {sparkline_svg(dl_history.get("val_rmse",[]), "#06b6d4")}
    <p style="font-size:.72rem;color:var(--muted);margin-top:10px">Purple = train loss &nbsp;|&nbsp; Cyan = val RMSE &nbsp;(both ↓ = good)</p>
  </div>
  <div class="card">
    <h2>⚙️ Best Optuna Hyperparameters</h2>
    <table class="param-table">
      <tr><td>Architecture</td><td style="color:var(--dl)">Input(5) → {layers_str} → 1</td></tr>
      <tr><td>Hidden layers</td><td>{n_lay}</td></tr>
      <tr><td>Activation</td><td>GELU</td></tr>
      <tr><td>Normalisation</td><td>BatchNorm1d per layer</td></tr>
      <tr><td>Learning Rate</td><td>{lr_str}</td></tr>
      <tr><td>Weight Decay</td><td>{wd_str}</td></tr>
      <tr><td>Batch Size</td><td>{bp.get("batch_size","?")}</td></tr>
      <tr><td>Noise Std (augment)</td><td>{ns_str}</td></tr>
      <tr><td>LR Schedule</td><td>CosineAnnealingLR</td></tr>
      <tr><td>Loss Function</td><td>HuberLoss (δ=1.0)</td></tr>
      <tr><td>Optuna Trials</td><td>{N_OPTUNA_TRIALS}</td></tr>
      <tr><td>K-Folds</td><td>5</td></tr>
      <tr><td>Final Aug Factor</td><td>8× Gaussian noise</td></tr>
    </table>
  </div>
</div>

<!-- FEATURE IMPORTANCE -->
<div class="card" style="margin-top:0">
  <h2>🌲 RF Feature Importances</h2>
  <p style="font-size:.78rem;color:var(--muted);margin-bottom:14px">
    Higher = more influence on irrigation_needed_mm prediction.
    DL does not expose per-feature importance natively.
  </p>
  {fi_bars_svg(rf.get("feature_importances",{}), "#059669")}
</div>

<!-- WHEN TO USE -->
<div class="grid2" style="margin-top:22px">
  <div class="card">
    <h2 style="color:var(--rf)">🌲 Choose Random Forest when…</h2>
    <ul class="when-list">
      <li>Small to medium dataset (&lt;5,000 rows)</li>
      <li>You need <strong>explainability</strong> (feature importances)</li>
      <li>No PyTorch / GPU available in production</li>
      <li>Fast inference without scaling overhead</li>
      <li>Robustness to outliers and noisy labels</li>
      <li>Simple single-file deployment (.pkl)</li>
    </ul>
  </div>
  <div class="card">
    <h2 style="color:var(--dl)">🧠 Choose Deep Learning when…</h2>
    <ul class="when-list">
      <li>Dataset grows beyond 5,000–10,000 rows</li>
      <li>Complex non-linear feature interactions</li>
      <li>Smaller model file on disk (.pt vs .pkl 9MB)</li>
      <li>Future: add satellite / image feature branches</li>
      <li>Uncertainty estimation via MC-Dropout</li>
      <li>Ensemble RF + DL for maximum accuracy</li>
    </ul>
  </div>
</div>

<!-- DATASET NOTE -->
<div class="card" style="margin-top:22px">
  <h2>📋 Dataset &amp; Methodology Note</h2>
  <p style="color:var(--muted);font-size:.88rem;line-height:1.9">
    Both models are trained on the same <strong>10,000-row synthetic dataset</strong>
    (5 crops × 4 stages × 500 samples) generated with the FAO-56 ETc formula + Gaussian noise.
    An 80/20 train/test split with <code>random_state=42</code> is used throughout.
    The DL pipeline adds <strong>8× Gaussian noise augmentation</strong> on the training set
    plus StandardScaler normalisation (fit on train, transform both splits — no leakage).
    Optuna runs <strong>{N_OPTUNA_TRIALS} trials</strong> with 5-fold KFold CV and a MedianPruner
    to find the optimal MLP architecture, learning rate, weight decay, batch size and noise level.
  </p>
</div>

<footer>Generated by KhetBuddy Irrigation Model Comparison Tool
  &nbsp;•&nbsp; RF (sklearn) vs PyTorch MLP (Optuna HPO)
  &nbsp;•&nbsp; KhetBuddy Smart Irrigation API v2</footer>
</body>
</html>"""

    # Inject trial count used
    html = html.replace("{N_OPTUNA_TRIALS}", str(N_OPTUNA_TRIALS))

    OUT_DIR.mkdir(exist_ok=True)
    OUT_PATH.write_text(html, encoding="utf-8")
    print(f"\n[OK] Report -> {OUT_PATH.resolve()}")
    print(f"   Winner : {winner}")
    print(f"   RF  RMSE={rt['rmse']:.4f}  R2={rt['r2']:.4f}  MAPE={rt['mape']:.2f}%")
    print(f"   DL  RMSE={dt['rmse']:.4f}  R2={dt['r2']:.4f}  MAPE={dt['mape']:.2f}%")


N_OPTUNA_TRIALS = 40

if __name__ == "__main__":
    main()
