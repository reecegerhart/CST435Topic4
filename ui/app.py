"""Streamlit UI -- Cloud #1 (Streamlit Community Cloud). A thin client: no torch, no model code.

  * forecasts and attention weights come from the FastAPI service over HTTPS,
  * the only direct database access is READ-ONLY, using the Supabase anon key
    (runs, predictions, sequences). Writes happen server-side only.

st.secrets: API_URL, SUPABASE_URL, SUPABASE_ANON_KEY  (see .streamlit/secrets.toml.example)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root, so `shared` imports on Streamlit Cloud

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from supabase import create_client

from shared.derivation import saturation_demo, worked_example

WINDOW, HORIZON = 48, 24
API_URL = st.secrets["API_URL"].rstrip("/")

st.set_page_config(page_title="Forecast-It", page_icon="🌡️", layout="wide")
st.title("🌡️ Forecast-It — 24-Hour Temperature Forecasts with Attention")
st.caption("Streamlit (this UI) → FastAPI on Render (LSTM vs. self-attention) → Supabase (corpus + audit trail).")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def sb():
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_ANON_KEY"])


def wake_api(max_wait: int = 90) -> bool:
    """Render's free tier sleeps after ~15 min idle and takes up to a minute to wake.

    Poll /healthz with a visible status box instead of letting the first click time out.
    Returns True once the API answers; the result is remembered for the session.
    """
    if st.session_state.get("api_awake"):
        return True
    deadline = time.time() + max_wait
    with st.status("Waking the forecast API (free-tier cold start, up to a minute)...", expanded=True) as status:
        while time.time() < deadline:
            try:
                r = requests.get(f"{API_URL}/healthz", timeout=10)
                if r.ok:
                    st.session_state["api_awake"] = True
                    status.update(label="API is awake.", state="complete", expanded=False)
                    return True
            except requests.RequestException:
                pass
            st.write("Still starting up...")
            time.sleep(5)
        status.update(label="The API did not wake in time.", state="error")
    return False


def api_post(path: str, payload: dict):
    """POST to the API. Waits out a cold start and turns every failure into a plain message."""
    if not wake_api():
        st.error("The forecast service is still starting. Wait a moment and press the button again. "
                 "Your input is kept, and the Recent Predictions and Baseline tabs still work.")
        return None
    try:
        r = requests.post(f"{API_URL}{path}", json=payload, timeout=120)
    except requests.RequestException as exc:
        st.session_state["api_awake"] = False
        st.error(f"Could not reach the forecast service ({type(exc).__name__}). Try again in a moment.")
        return None
    if r.status_code == 422:
        st.error("The API rejected that input: " + str(r.json().get("detail"))[:300])
        return None
    if r.status_code == 404:
        st.error("That model run no longer exists. Pick another run.")
        return None
    if not r.ok:
        st.error(f"The forecast service returned an error ({r.status_code}). Try again shortly.")
        return None
    return r.json()


@st.cache_data(ttl=30)
def load_runs() -> pd.DataFrame:
    try:
        rows = sb().table("runs").select("*").order("created_at", desc=True).limit(50).execute().data
    except Exception:  # noqa: BLE001  (database unreachable: show empty-state messages, not a stack trace)
        rows = []
    return pd.DataFrame(rows)


def read_doc(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    except FileNotFoundError:
        return f"_{path} not found (the Streamlit app's working directory must be the repo root)._"


def latest_run(runs: pd.DataFrame, model_type: str):
    sub = runs[runs["model_type"] == model_type] if not runs.empty else runs
    return None if sub.empty else sub.iloc[0].to_dict()


def heatmap(matrix, title: str):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(np.asarray(matrix), cmap="viridis", aspect="auto")
    ax.set_xlabel("attended-to hour (0 = oldest, 47 = most recent)")
    ax.set_ylabel("query hour")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="attention weight")
    fig.tight_layout()
    return fig


def attention_bar(row, title: str = "Which past hours the forecast looked at"):
    fig, ax = plt.subplots(figsize=(7, 2.4))
    hours_ago = np.arange(WINDOW)[::-1]
    ax.bar(hours_ago, row, color="#2a6f97")
    ax.invert_xaxis()
    ax.set_xlabel("hours before the forecast was made")
    ax.set_ylabel("weight")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def window_plot(window, target=None, preds: dict | None = None, title: str = ""):
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.plot(range(-WINDOW + 1, 1), window, color="#444", label="last 48 h (input)")
    if target is not None:
        ax.scatter([HORIZON], [target], color="black", zorder=3, label="actual +24 h")
    for name, (v, color) in (preds or {}).items():
        ax.scatter([HORIZON], [v], color=color, marker="x", s=70, zorder=3, label=f"{name} forecast")
    ax.set_xlabel("hours relative to forecast time")
    ax.set_ylabel("°C")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return fig


tabs = st.tabs(["Concepts", "Try It", "Baseline vs. Attention", "Recent Predictions", "Failure Gallery",
                "Model Card", "Ethics & Risk"])

# ---------------------------------------------------------------------------
# Concepts
# ---------------------------------------------------------------------------
with tabs[0]:
    st.header("From a recurrent step to scaled dot-product attention")
    st.markdown(
        "The input is 48 hourly temperatures $x_1,\\dots,x_{48}$. Each hour is first embedded into a "
        "vector (plus a sinusoidal position code, because attention by itself cannot tell hour 3 from hour 40). "
        "Call the resulting matrix $X \\in \\mathbb{R}^{48\\times d}$."
    )
    st.markdown("**1. Three learned projections** turn every hour into a query, a key and a value:")
    st.latex(r"Q = XW_Q,\qquad K = XW_K,\qquad V = XW_V")
    st.markdown("**2. Compatibility scores.** Hour $i$ asks a question ($q_i$); hour $j$ advertises what it holds ($k_j$). "
                "Their dot product measures how well they match:")
    st.latex(r"S_{ij} = \frac{q_i \cdot k_j}{\sqrt{d_k}}")
    st.markdown("The $\\sqrt{d_k}$ divisor is justified numerically in the next section: without it the scores grow like "
                "$\\sqrt{d_k}$, the softmax saturates and its gradients vanish.")
    st.markdown("**3. Softmax over each row** turns scores into weights that sum to one:")
    st.latex(r"A_{ij} = \frac{e^{S_{ij}}}{\sum_{k} e^{S_{ik}}}")
    st.markdown("**4. Weighted sum of values**, and the whole block in one line:")
    st.latex(r"\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V")
    st.markdown("The forecast is read from the **last hour's output row**, so row 48 of $A$ shows which past hours drove it.")
    st.subheader("Worked numerical example (3 hours, d_k = 2)")
    ex = worked_example()
    st.markdown("Take $X = Q = K$ (identity projections, so every number can be checked by hand) and a value matrix $V$:")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**Q = K**"); c1.table(pd.DataFrame(ex["Q"], columns=["f1", "f2"]))
    c2.markdown("**V**"); c2.table(pd.DataFrame(ex["V"], columns=["v1", "v2"]))
    c3.markdown("**QKᵀ (raw scores)**"); c3.table(pd.DataFrame(ex["raw"]).round(3))
    c1, c2, c3 = st.columns(3)
    c1.markdown("**÷ √2 (scaled)**"); c1.table(pd.DataFrame(ex["scaled"]).round(4))
    c2.markdown("**softmax per row (A)**"); c2.table(pd.DataFrame(ex["weights"]).round(4))
    c3.markdown("**A · V (output)**"); c3.table(pd.DataFrame(ex["output"], columns=["o1", "o2"]).round(4))
    st.markdown(
        "Row 1 by hand: scaled scores are $(0.7071,\\ 0,\\ 0.7071)$. Exponentials are $(2.028,\\ 1,\\ 2.028)$, "
        "which sum to $5.056$, so the weights are $(0.4011,\\ 0.1978,\\ 0.4011)$. The output is "
        "$0.4011\\cdot(1,2) + 0.1978\\cdot(3,4) + 0.4011\\cdot(5,6) = (3.000,\\ 4.000)$. Hours 1 and 3 share the "
        "weight because they match query 1 equally well."
    )

    st.subheader("Why divide by √d_k? The softmax saturation experiment")
    st.markdown(
        "If the entries of $q$ and $k$ have unit variance, $q\\cdot k$ is a sum of $d_k$ unit-variance terms, so its "
        "standard deviation is $\\sqrt{d_k}$. Big scores push the softmax to a one-hot row, and a one-hot softmax has a "
        "Jacobian $\\mathrm{diag}(p) - pp^{\\top}$ close to zero, so almost no gradient reaches $W_Q$ and $W_K$. "
        "Dividing by $\\sqrt{d_k}$ restores unit variance at any width. Measured over 48 keys (our window length), "
        "300 random queries:"
    )
    rows = []
    for d in (4, 32, 128, 512):
        r = saturation_demo(d)
        rows.append({"d_k": d,
                     "score std, raw": r["score_std_unscaled"], "score std, scaled": r["score_std_scaled"],
                     "largest weight, raw": r["max_weight_unscaled"], "largest weight, scaled": r["max_weight_scaled"],
                     "gradient size, raw": r["jac_norm_unscaled"], "gradient size, scaled": r["jac_norm_scaled"]})
    st.table(pd.DataFrame(rows).set_index("d_k").round(3))
    st.caption("Largest weight near 1.0 means the row is one-hot (saturated). Gradient size is the Frobenius norm of the "
               "softmax Jacobian: it collapses without scaling and stays flat with it. Our model uses d_k = 32.")

    st.subheader("Recurrent step vs. attention step")
    st.table(
        pd.DataFrame(
            {
                "": ["Core operation", "Path from hour 1 to the output", "Parallel over time?", "Order information",
                     "Cost per window", "Built-in explanation"],
                "LSTM (recurrent)": [
                    r"h_t = f(h_{t-1}, x_t), gated",
                    "47 sequential steps (gradient must survive them)",
                    "No: step t waits for step t-1",
                    "Implicit in the order of updates",
                    "O(T · d²)",
                    "None (hidden states are opaque)",
                ],
                "Self-attention": [
                    r"softmax(QKᵀ/√d)V, all pairs at once",
                    "1 step (any hour talks directly to any hour)",
                    "Yes: one matrix multiply",
                    "Must be added (positional encoding)",
                    "O(T² · d)",
                    "The 48×48 weight matrix A",
                ],
            }
        ).set_index("")
    )

# ---------------------------------------------------------------------------
# Try It
# ---------------------------------------------------------------------------
with tabs[1]:
    st.header("Try it")
    runs = load_runs()
    if runs.empty:
        st.info("No trained runs yet. Run `python -m api.train_cli` to train both models.")
    else:
        labels = {int(r.id): f"run {int(r.id)} · {r.model_type} · MAE {r.test_mae:.2f}°C" for r in runs.itertuples()}
        default = latest_run(runs, "attention")
        run_id = st.selectbox("Model run", list(labels), format_func=labels.get,
                              index=list(labels).index(int(default["id"])) if default else 0)

        if st.button("Load a real 48-hour window from the test set"):
            rows = (sb().table("sequences").select("value").eq("split", "test")
                    .order("ts", desc=True).limit(2000).execute().data)
            vals = [r["value"] for r in rows][::-1]
            if len(vals) >= WINDOW:
                start = int(np.random.default_rng().integers(0, len(vals) - WINDOW + 1))
                st.session_state["window_text"] = ", ".join(f"{v:.1f}" for v in vals[start : start + WINDOW])
        text = st.text_area("Last 48 hourly temperatures in °C, comma-separated, oldest first",
                            key="window_text", height=110)

        if st.button("Forecast +24 h", type="primary"):
            try:
                window = [float(t) for t in text.replace("\n", " ").split(",") if t.strip()]
            except ValueError:
                window = None
                st.error("Could not parse the numbers. Use comma-separated values like 4.2, 4.0, ...")
            if window is not None and len(window) != WINDOW:
                st.error(f"Need exactly {WINDOW} values; got {len(window)}.")
            elif window is not None:
                resp = api_post("/predict", {"run_id": int(run_id), "window": window})
                if resp:
                    c1, c2 = st.columns([1, 2])
                    c1.metric("Forecast, 24 h ahead", f"{resp['prediction']:.1f} °C")
                    c1.caption(f"≈90% band: {resp['interval_low']:.1f} to {resp['interval_high']:.1f} °C "
                               f"({resp['interval_note'].lower()})")
                    c1.caption(f"Logged to Supabase as hash {resp['input_hash'][:12]}…")
                    c2.pyplot(window_plot(window, preds={resp["model_type"]: (resp["prediction"], "#c1121f")},
                                          title="Input window and forecast"))
                    if resp["attention_matrix"]:
                        h1, h2 = st.columns(2)
                        h1.pyplot(heatmap(resp["attention_matrix"], "Self-attention matrix (48×48)"))
                        h2.pyplot(attention_bar(resp["attention_last_row"]))
                    else:
                        st.info("The LSTM baseline has no attention weights. Pick an attention run to see which hours mattered.")

# ---------------------------------------------------------------------------
# Baseline vs. Attention
# ---------------------------------------------------------------------------
with tabs[2]:
    st.header("Baseline vs. attention")
    runs = load_runs()
    lstm, attn = latest_run(runs, "lstm"), latest_run(runs, "attention")
    if not (lstm and attn):
        st.info("Train both models first (`python -m api.train_cli`).")
    else:
        st.table(pd.DataFrame(
            {
                "Test MAE (°C)": [lstm["test_mae"], attn["test_mae"], lstm["persistence_mae"]],
                "Test MSE": [lstm["test_mse"], attn["test_mse"], np.nan],
                "Parameters": [lstm["n_params"], attn["n_params"], 0],
                "Train time (s)": [lstm["train_seconds"], attn["train_seconds"], 0],
            },
            index=[f"LSTM (run {int(lstm['id'])})", f"Attention (run {int(attn['id'])})", "Persistence (tomorrow = now)"],
        ).round(3))
        st.caption("Same data, scaler, optimizer, loss, epoch budget and seed for both models. Values come from the `runs` table.")
        st.subheader("Three illustrative test inputs")
        cols = st.columns(3)
        for i, col in enumerate(cols):
            a_ex, l_ex = attn["examples"]["illustrative"][i], lstm["examples"]["illustrative"][i]
            col.pyplot(window_plot(a_ex["window"], a_ex["target"],
                                   {"LSTM": (l_ex["prediction"], "#e07a1f"), "Attention": (a_ex["prediction"], "#c1121f")},
                                   f"Example {i + 1}"))
            col.caption(f"Actual {a_ex['target']:.1f}°C · LSTM {l_ex['prediction']:.1f} (err {l_ex['abs_error']:.1f}) · "
                        f"Attention {a_ex['prediction']:.1f} (err {a_ex['abs_error']:.1f}). "
                        f"Attention peaked {a_ex['attention_peak_hours_ago']} h back.")
            col.pyplot(attention_bar(a_ex["attention"], "Attention (last row)"))
        peaks = [e["attention_peak_hours_ago"] for e in attn["examples"]["illustrative"]]
        st.markdown(
            f"**How to read these.** The bars are row 48 of the attention matrix: the weights the *last* hour used to read the "
            f"other 47. In these three inputs the largest weight sits {peaks[0]}, {peaks[1]} and {peaks[2]} hours back. "
            "Weight near 24 h or 48 h back means the model is reusing the same time of day, which suits a daily temperature cycle; "
            "weight near 0 h back means it is extrapolating from the latest reading. This is possible because every hour is one "
            "matrix multiply away from every other hour (no 47-step recurrent path), and because the softmax forces each row to "
            "sum to 1, so a bar is a *share* of the model's attention, not a measure of temperature or of confidence. "
            "The weights also depend on the sinusoidal position code: without it the block could not tell hour 3 from hour 40."
        )
        st.markdown(
            "**Structural reading of the table.** The LSTM must pass information through 48 gated updates, so its parameter count is "
            "dominated by the four gate matrices and its training cannot be parallelised across time. The attention block "
            "uses three projections and one T×T score matrix: it trains in parallel but costs O(T²) memory per window, and it "
            "returns an inspectable matrix that the LSTM cannot. Compare both rows with the persistence row: because the horizon "
            "is exactly one daily cycle, \"tomorrow = now\" is a strong reference."
        )

# ---------------------------------------------------------------------------
# Recent Predictions
# ---------------------------------------------------------------------------
with tabs[3]:
    st.header("Recent predictions")
    st.caption("Read directly from Supabase with the anon key. Only a hash of each input is stored, never the raw readings.")
    runs_df = load_runs()
    try:
        rows = (sb().table("predictions").select("*").order("created_at", desc=True).limit(100).execute().data)
    except Exception as exc:  # noqa: BLE001
        rows, _ = [], st.error(f"Could not read predictions: {exc}")
    if not rows:
        st.info("No predictions yet. Make one on the Try It tab.")
    else:
        df = pd.DataFrame(rows)
        show = df.assign(input_hash=df["input_hash"].str[:12] + "…", has_attention=df["attention_vector_json"].notna())
        st.dataframe(show[["id", "created_at", "served_by_run_id", "predicted_value", "has_attention", "input_hash"]],
                     use_container_width=True, hide_index=True)   # click a header to sort
        with_attn = df[df["attention_vector_json"].notna()]
        if not with_attn.empty:
            pick = st.selectbox("Drill down: prediction id", with_attn["id"].tolist())
            row = with_attn[with_attn["id"] == pick].iloc[0]
            run_row = runs_df[runs_df["id"] == row["served_by_run_id"]] if not runs_df.empty else runs_df
            who = f"run {int(row['served_by_run_id'])}" + (f" ({run_row.iloc[0]['model_type']})" if not run_row.empty else "")
            st.markdown(f"**Prediction {pick}** · {row['predicted_value']:.1f} °C · served by {who} · "
                        f"input hash `{row['input_hash'][:16]}…` · {row['created_at']}")
            d1, d2 = st.columns(2)
            vec = row["attention_vector_json"]
            d1.pyplot(heatmap([vec], f"Attention heatmap, prediction {pick}"))
            d2.pyplot(attention_bar(vec))
            peak = int(WINDOW - 1 - int(np.argmax(vec)))
            st.caption(f"Most attended hour: {peak} h before the forecast was made (weight {max(vec):.2f}). "
                       "Stored attention is the last row of the 48×48 matrix; rows sum to 1.")

# ---------------------------------------------------------------------------
# Failure Gallery
# ---------------------------------------------------------------------------
with tabs[4]:
    st.header("Failure gallery: confidently wrong")
    attn = latest_run(load_runs(), "attention")
    if not attn or not (attn.get("examples") or {}).get("failures"):
        st.info("Train the attention model first.")
    else:
        st.markdown(
            "A regressor has no built-in confidence, so we define one from the attention itself: a forecast is "
            "**confident** when its attention is sharply focused (entropy in the lowest 20% of the test set). "
            "These are the three most-wrong forecasts among those confident ones."
        )
        for i, f in enumerate(attn["examples"]["failures"], 1):
            c1, c2 = st.columns(2)
            c1.pyplot(window_plot(f["window"], f["target"], {"Attention": (f["prediction"], "#c1121f")}, f"Failure {i}"))
            c2.pyplot(attention_bar(f["attention"], f"Attention (entropy {f['attention_entropy']})"))
            move = f["target"] - f["window"][-1]
            st.markdown(
                f"**Failure {i}.** Forecast {f['prediction']:.1f}°C, actual {f['target']:.1f}°C (off by {f['abs_error']:.1f}°C). "
                f"The temperature actually moved {move:+.1f}°C from the last observed hour, and the model focused most on the reading "
                f"{f['attention_peak_hours_ago']} h back. Sharp focus on a few hours means the model extrapolates from the daily/trend "
                f"pattern in that slice; it cannot see the weather front, pressure change or cloud cover that actually drove the miss, "
                f"because the only input is past temperature."
            )
        st.markdown(
            "**Takeaway.** Peaked attention reads as certainty but is not a probability. It says *where the model looked*, "
            "not *how likely it is to be right*. That is why the app also shows an empirical error band and a persistence baseline."
        )

# ---------------------------------------------------------------------------
# Model Card
# ---------------------------------------------------------------------------
with tabs[5]:
    st.markdown(read_doc("MODEL_CARD.md"))
    with st.expander("Dataset card"):
        st.markdown(read_doc("DATASET_CARD.md"))

# ---------------------------------------------------------------------------
# Ethics & Risk
# ---------------------------------------------------------------------------
with tabs[6]:
    st.markdown(read_doc("docs/ETHICS.md"))
