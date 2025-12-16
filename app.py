import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from pathlib import Path

from pricing_engine.data import generate_synthetic_sku
from pricing_engine.data_uci import make_sku_week_panel, eligible_skus
from pricing_engine.core import (
    estimate_loglog_elasticity,
    bootstrap_optimal_price,
    robust_optimal_price,
    profit_distribution_at_price,
)

# ============================
# Config
# ============================
RAW_UCI_PATH = Path("data/Online Retail.xlsx")
PANEL_PARQUET_PATH = Path("data/processed/uci_sku_week.parquet")

DEFAULT_BOOT_SEED = 42
DEFAULT_N_BOOT = 300

DEFAULT_MAX_MOVE_FRAC = 0.10      # ±10% around median price
DEFAULT_LEVERAGE_TH = 0.05        # <5% movement => HOLD

# Absolute downside risk cap as a fraction of baseline median profit (prevents ratio blow-ups)
DEFAULT_ABS_DOWNSIDE_CAP_FRAC = 0.25  # 25% of baseline median profit (tune via advanced)

# ============================
# Data utilities
# ============================
@st.cache_data(show_spinner=False)
def load_uci_panel() -> pd.DataFrame:
    if PANEL_PARQUET_PATH.exists():
        return pd.read_parquet(PANEL_PARQUET_PATH)

    if not RAW_UCI_PATH.exists():
        raise FileNotFoundError(
            f"Missing both parquet and raw file.\n"
            f"Expected parquet: {PANEL_PARQUET_PATH}\n"
            f"Fallback raw: {RAW_UCI_PATH}"
        )

    df_raw = pd.read_excel(RAW_UCI_PATH)
    panel = make_sku_week_panel(df_raw)

    PANEL_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(PANEL_PARQUET_PATH, index=False)
    return panel


def standardize_engine_df(df: pd.DataFrame) -> pd.DataFrame:
    if "price" not in df.columns:
        raise KeyError("df must contain 'price'.")
    if "qty" in df.columns:
        q_col = "qty"
    elif "demand" in df.columns:
        q_col = "demand"
    else:
        raise KeyError("df must contain 'qty' or 'demand'.")
    return df[["price", q_col]].copy().rename(columns={q_col: "qty"})


def _week_col(panel: pd.DataFrame) -> str:
    if "week" in panel.columns:
        return "week"
    if "Week" in panel.columns:
        return "Week"
    raise KeyError("panel must contain 'week' or 'Week'.")

# ============================
# Decision engine
# ============================
def compute_bundle(
    df_engine: pd.DataFrame,
    cost: float,
    n_boot: int,
    risk_lambda: float,
    downside_q: float,
    seed: int = DEFAULT_BOOT_SEED,
    n_grid: int = 250,
    max_move_frac: float = DEFAULT_MAX_MOVE_FRAC,
    leverage_threshold: float = DEFAULT_LEVERAGE_TH,
    # relative cap
    max_downside_frac: float = 0.05,
    # absolute cap (fraction of baseline median profit)
    abs_downside_cap_frac: float = DEFAULT_ABS_DOWNSIDE_CAP_FRAC,
) -> dict:
    # Point estimate exists but will not be shown (bootstrap summary will be shown instead)
    _a_hat, b_hat = estimate_loglog_elasticity(df_engine)

    boot = bootstrap_optimal_price(df_engine, cost=float(cost), n_boot=int(n_boot), seed=int(seed))
    params = boot[["intercept", "elasticity"]]

    # price grid around median within allowed move window and observed min/max
    p_center = float(df_engine["price"].median())
    p_min = max(float(df_engine["price"].min()), p_center * (1 - max_move_frac))
    p_max = min(float(df_engine["price"].max()), p_center * (1 + max_move_frac))
    p_grid = np.linspace(p_min, p_max, int(n_grid)).astype(float)

    def solve(lmbda: float) -> dict:
        sol = robust_optimal_price(
            boot_params=params,
            cost=float(cost),
            price_grid=p_grid,
            risk_lambda=float(lmbda),
            downside_quantile=float(downside_q),
        )
        price = float(sol["price"])
        stats = profit_distribution_at_price(params, float(cost), price, q=float(downside_q))
        return {"price": price, "stats": stats}

    naive = solve(0.0)
    rob = naive if risk_lambda == 0.0 else solve(risk_lambda)

    # profit bands across grid (for proof plot)
    A = np.exp(params["intercept"].values)
    beta = params["elasticity"].values
    profit_mat = (p_grid[None, :] - float(cost)) * (A[:, None] * (p_grid[None, :] ** beta[:, None]))
    med_profit = np.median(profit_mat, axis=0)
    q_low = np.quantile(profit_mat, float(downside_q), axis=0)
    q_high = np.quantile(profit_mat, 1.0 - float(downside_q), axis=0)

    # Feasibility: existence of at least one price with positive median AND positive downside
    feasible_mask = (med_profit > 0) & (q_low > 0)
    any_feasible = bool(np.any(feasible_mask))

    # Leverage: how much median profit moves across the grid (scale-safe)
    profit_range = float(np.max(med_profit) - np.min(med_profit))
    profit_scale = float(max(np.max(np.abs(med_profit)), 1e-9))
    leverage_frac = profit_range / profit_scale

    # Baseline = status quo (median observed price)
    baseline_price = p_center
    baseline_stats = profit_distribution_at_price(params, float(cost), float(baseline_price), q=float(downside_q))
    baseline_med = float(baseline_stats["median_profit"])

    # Downside definitions: relative + absolute
    downside_risk = float(rob["stats"]["downside_risk"])
    # Relative downside normalized by baseline (not recommended) to avoid blow-ups near 0
    downside_fraction = float(downside_risk / max(abs(baseline_med), 1e-9))
    # Absolute downside cap tied to baseline median profit magnitude (>=0)
    abs_downside_cap = float(abs_downside_cap_frac * max(abs(baseline_med), 0.0))

    # Decide
    if not any_feasible:
        decision = "NO-GO"
        rec_price, rec_stats = rob["price"], rob["stats"]
        rationale = "No feasible price yields positive median and positive downside profit (q-down) under uncertainty. Do not deploy."
        tone = "error"

    elif risk_lambda == 0.0:
        decision = "OPTIMIZE"
        rec_price, rec_stats = naive["price"], naive["stats"]
        rationale = "Risk-neutral optimization. Deploy profit-maximizing price."
        tone = "success"

    elif leverage_frac < leverage_threshold:
        decision = "HOLD"
        rec_price, rec_stats = baseline_price, baseline_stats
        rationale = "Profit is positive but not sensitive to price. Deploy baseline (status quo)."
        tone = "warning"

    elif (downside_fraction > max_downside_frac) or (downside_risk > abs_downside_cap):
        decision = "HOLD"
        rec_price, rec_stats = baseline_price, baseline_stats
        rationale = "Downside variability is too high for a price change (relative/absolute cap). Deploy baseline (status quo)."
        tone = "warning"

    else:
        decision = "OPTIMIZE"
        rec_price, rec_stats = rob["price"], rob["stats"]
        rationale = "Price materially affects outcomes with acceptable downside risk. Deploy robust price."
        tone = "success"

    rec_med = float(rec_stats["median_profit"])
    naive_med = float(naive["stats"]["median_profit"])
    med_delta_pct = 100.0 * (rec_med - naive_med) / max(abs(naive_med), 1e-9)

    # Bootstrap elasticity summary (use this in UI)
    beta_med = float(np.median(beta))
    beta_p10, beta_p90 = (float(x) for x in np.quantile(beta, [0.10, 0.90]))

    return {
        "b_hat": float(b_hat),  # kept for reference; UI should prefer bootstrap summary
        "beta_boot": {"median": beta_med, "p10": beta_p10, "p90": beta_p90},
        "grid": p_grid,
        "bands": {"median": med_profit, "q_low": q_low, "q_high": q_high},
        "rob": rob,
        "naive": naive,
        "baseline": {"price": float(baseline_price), "stats": baseline_stats},
        "recommended": {"price": float(rec_price), "stats": rec_stats},
        "kpis": {
            "decision": decision,
            "tone": tone,
            "rationale": rationale,
            "downside_risk": float(downside_risk),
            "downside_fraction": float(downside_fraction),
            "max_downside_frac": float(max_downside_frac),
            "abs_downside_cap": float(abs_downside_cap),
            "abs_downside_cap_frac": float(abs_downside_cap_frac),
            "leverage_frac": float(leverage_frac),
            "median_profit": float(rec_stats["median_profit"]),
            "q_down_profit": float(rec_stats["q_down_profit"]),
            "median_delta_pct": float(med_delta_pct),
        },
    }


def render_plot(bundle: dict, downside_q: float) -> go.Figure:
    p = bundle["grid"]
    b = bundle["bands"]
    rec = bundle["recommended"]["price"]
    naive = bundle["naive"]["price"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p, y=b["median"], mode="lines", name="Median profit"))
    fig.add_trace(go.Scatter(x=p, y=b["q_low"], mode="lines", name=f"Downside (q{int(downside_q*100)})"))
    fig.add_trace(go.Scatter(x=p, y=b["q_high"], mode="lines", name=f"Upside (q{int((1-downside_q)*100)})"))

    fig.add_vline(x=rec, line=dict(color="green", width=3))
    fig.add_annotation(
        x=rec,
        y=float(np.max(b["median"])),
        text=f"Deploy €{rec:.2f}",
        showarrow=True,
        arrowhead=2,
        ax=40,
        ay=-40,
        font=dict(color="green"),
    )

    fig.add_vline(x=naive, line=dict(color="gray", width=2, dash="dash"))
    fig.add_annotation(
        x=naive,
        y=float(np.min(b["median"])),
        text=f"Naïve-opt €{naive:.2f}",
        showarrow=True,
        arrowhead=2,
        ax=-40,
        ay=40,
        font=dict(color="gray"),
    )

    fig.update_layout(
        xaxis_title="Price",
        yaxis_title="Profit",
        hovermode="x unified",
        margin=dict(l=10, r=10, t=10, b=10),
    )
    return fig


# ============================
# UI
# ============================
st.set_page_config(page_title="Pricing Decision — Robust Price", layout="wide")
st.title("Pricing Decision")
st.caption("One output: deploy price. One proof: profit vs price under uncertainty.")

# Attempt to load UCI panel (optional)
panel_uci = None
try:
    panel_uci = load_uci_panel()
except Exception:
    panel_uci = None

# If parquet isn't available, hide UCI mode entirely (public-repo safe)
st.sidebar.header("1) Choose data")
dataset_choices = ["Synthetic"] if panel_uci is None else ["Synthetic", "UCI Online Retail"]
dataset_mode = st.sidebar.radio("Dataset", dataset_choices, index=0)

st.sidebar.header("2) Economics")
if dataset_mode == "Synthetic":
    cost = st.sidebar.slider("Unit cost", 0.0, 20.0, 4.0, 0.1)
else:
    cost_frac = st.sidebar.slider("Cost as % of current median price", 0.30, 0.80, 0.50, 0.05)

st.sidebar.header("3) Risk appetite")
risk_profile = st.sidebar.radio("Risk appetite", ["Risk-neutral", "Risk-averse"], index=0)

profile_map = {
    "Risk-neutral": {"lambda": 0.0, "q": 0.20, "max_downside_frac": 0.20, "abs_cap_frac": 0.50},
    "Risk-averse":  {"lambda": 1.5, "q": 0.05, "max_downside_frac": 0.03, "abs_cap_frac": 0.20},
}
risk_lambda = float(profile_map[risk_profile]["lambda"])
downside_q = float(profile_map[risk_profile]["q"])
max_downside_frac = float(profile_map[risk_profile]["max_downside_frac"])
abs_cap_frac = float(profile_map[risk_profile]["abs_cap_frac"])

show_advanced = st.sidebar.checkbox("Show advanced controls", value=False)
if show_advanced:
    n_boot = st.sidebar.slider("Bootstrap draws", 100, 800, DEFAULT_N_BOOT, 50)
    max_move_frac = st.sidebar.slider("Allowed price move (±)", 0.05, 0.25, DEFAULT_MAX_MOVE_FRAC, 0.01)
    leverage_th = st.sidebar.slider("Leverage threshold", 0.01, 0.15, DEFAULT_LEVERAGE_TH, 0.01)
    abs_cap_frac = st.sidebar.slider("Abs downside cap (% of baseline median)", 0.05, 1.00, abs_cap_frac, 0.05)
else:
    n_boot = DEFAULT_N_BOOT
    max_move_frac = DEFAULT_MAX_MOVE_FRAC
    leverage_th = DEFAULT_LEVERAGE_TH

# Build df_engine
if dataset_mode == "Synthetic":
    st.sidebar.header("4) Synthetic (optional)")
    seed = int(st.sidebar.number_input("Seed", min_value=0, value=42, step=1))
    noise_std = st.sidebar.slider("Demand noise", 0.01, 0.40, 0.15, 0.01)
    true_elasticity = st.sidebar.slider("True elasticity", -3.0, -0.2, -1.5, 0.1)

    df_raw = generate_synthetic_sku(elasticity=true_elasticity, noise_std=noise_std, seed=seed)
    df_engine = standardize_engine_df(df_raw)
    source_label = "Synthetic"
    time_unit = "per period (synthetic)"
else:
    st.sidebar.header("4) Pick SKU")
    min_weeks = st.sidebar.slider("Min weeks", 10, 52, 26, 1)
    min_price_points = st.sidebar.slider("Min distinct prices", 3, 20, 8, 1)
    min_total_qty = st.sidebar.slider("Min total qty", 50, 2000, 200, 50)

    skus = eligible_skus(panel_uci, min_weeks=min_weeks, min_price_points=min_price_points, min_total_qty=min_total_qty)
    if not skus:
        st.error("No SKUs pass governance thresholds. Lower thresholds or use Synthetic.")
        st.stop()

    sku_selected = st.sidebar.selectbox("SKU (StockCode)", skus, index=0)
    wk = _week_col(panel_uci)
    sku_panel = panel_uci.loc[panel_uci["StockCode"] == sku_selected].sort_values(wk)

    df_engine = standardize_engine_df(sku_panel[["avg_price", "qty"]].rename(columns={"avg_price": "price"}))
    median_price = float(df_engine["price"].median())
    cost = float(cost_frac * median_price)

    seed = DEFAULT_BOOT_SEED
    source_label = f"UCI — {sku_selected}"
    time_unit = "per week"

# ============================
# Risk sensitivity check (compute both profiles every run)
# ============================
bundle_rn = compute_bundle(
    df_engine=df_engine,
    cost=float(cost),
    n_boot=int(n_boot),
    risk_lambda=float(profile_map["Risk-neutral"]["lambda"]),
    downside_q=float(profile_map["Risk-neutral"]["q"]),
    seed=int(seed),
    max_move_frac=float(max_move_frac),
    leverage_threshold=float(leverage_th),
    max_downside_frac=float(profile_map["Risk-neutral"]["max_downside_frac"]),
    abs_downside_cap_frac=float(profile_map["Risk-neutral"]["abs_cap_frac"]),
)

bundle_ra = compute_bundle(
    df_engine=df_engine,
    cost=float(cost),
    n_boot=int(n_boot),
    risk_lambda=float(profile_map["Risk-averse"]["lambda"]),
    downside_q=float(profile_map["Risk-averse"]["q"]),
    seed=int(seed),
    max_move_frac=float(max_move_frac),
    leverage_threshold=float(leverage_th),
    max_downside_frac=float(profile_map["Risk-averse"]["max_downside_frac"]),
    abs_downside_cap_frac=float(profile_map["Risk-averse"]["abs_cap_frac"]),
)

PRICE_EPS = 1e-6
same_price = abs(bundle_rn["recommended"]["price"] - bundle_ra["recommended"]["price"]) <= PRICE_EPS
same_decision = bundle_rn["kpis"]["decision"] == bundle_ra["kpis"]["decision"]
risk_sensitive = (not same_price) or (not same_decision)

bundle = bundle_rn if risk_profile == "Risk-neutral" else bundle_ra

k = bundle["kpis"]
rec_price = bundle["recommended"]["price"]
naive_price = bundle["naive"]["price"]

# Risk message
if risk_sensitive:
    st.warning(
        f"Risk appetite changes the recommendation: "
        f"Risk-neutral {bundle_rn['kpis']['decision']} @ €{bundle_rn['recommended']['price']:.2f} | "
        f"Risk-averse {bundle_ra['kpis']['decision']} @ €{bundle_ra['recommended']['price']:.2f}"
    )
else:
    st.info("Risk appetite does not change the recommendation for this dataset/SKU.")

# Time-unit clarification (pre-empts “model units” criticism)
st.caption(f"Source: {source_label} | Risk profile: {risk_profile} | Profit shown: **{time_unit}**")

# Decision banner
left, right = st.columns([2, 1], vertical_alignment="center")
with left:
    st.markdown(f"### Deploy **€{rec_price:.2f}**")
    st.write(k["rationale"])
with right:
    st.metric("Decision", k["decision"])

# KPI tiles
beta_boot = bundle["beta_boot"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Elasticity (bootstrap median)", f"{beta_boot['median']:.3f}")
c2.metric("Median profit", f"{k['median_profit']:.2f}")
c3.metric(f"Downside profit (q{int(downside_q*100)})", f"{k['q_down_profit']:.2f}")
c4.metric("Median vs Naïve-opt", f"{k['median_delta_pct']:+.1f}%")

st.caption(f"Elasticity uncertainty: p10={beta_boot['p10']:.3f}, p90={beta_boot['p90']:.3f}")

# HOLD explanation
if k["decision"] == "HOLD":
    if k["leverage_frac"] < leverage_th:
        st.caption(
            f"HOLD triggered: low leverage {k['leverage_frac']*100:.1f}% "
            f"< threshold {leverage_th*100:.1f}% (price barely changes profit)."
        )
    else:
        st.caption(
            f"HOLD triggered: downside risk too high. "
            f"Relative={k['downside_fraction']*100:.1f}% (cap {k['max_downside_frac']*100:.1f}%), "
            f"Absolute={k['downside_risk']:.2f} (cap {k['abs_downside_cap']:.2f})."
        )

# Tone message
if k["tone"] == "success":
    st.success(f"DECISION: {k['decision']} — deploy €{rec_price:.2f}")
elif k["tone"] == "warning":
    st.warning(f"DECISION: {k['decision']} — deploy baseline €{rec_price:.2f}")
else:
    st.error(f"DECISION: {k['decision']} — no deployment recommended")

# Proof chart
st.subheader("Proof: profit under uncertainty across feasible prices")
st.caption(
    "This is an observational pricing decision demo (not a causal price elasticity estimate)."
)

fig = render_plot(bundle, downside_q=downside_q)
st.plotly_chart(fig, use_container_width=True)

# Decision card
baseline_price = bundle["baseline"]["price"]
baseline_med = bundle["baseline"]["stats"]["median_profit"]
baseline_q = bundle["baseline"]["stats"]["q_down_profit"]

st.subheader("Decision Card (copy/paste)")
st.code(
    f"""Decision: Deploy price €{rec_price:.2f}

Source: {source_label}
Risk profile: {risk_profile}
Profit unit: {time_unit}

Why:
- Elasticity (bootstrap median): {beta_boot['median']:.3f} (p10 {beta_boot['p10']:.3f}, p90 {beta_boot['p90']:.3f})
- Median profit (recommended): {k['median_profit']:.2f}
- Downside profit (q{int(downside_q*100)}): {k['q_down_profit']:.2f}
- Downside risk (absolute): {k['downside_risk']:.2f} (cap {k['abs_downside_cap']:.2f} = {k['abs_downside_cap_frac']*100:.0f}% of baseline median)
- Downside fraction (vs baseline median): {k['downside_fraction']*100:.1f}% (cap {k['max_downside_frac']*100:.1f}%)
- Leverage: {k['leverage_frac']*100:.1f}%

Baseline (current median price): €{baseline_price:.2f}
- Baseline median profit: {baseline_med:.2f}
- Baseline downside profit (q{int(downside_q*100)}): {baseline_q:.2f}

Naïve-opt (risk-neutral optimizer): €{naive_price:.2f}
Rationale: {k['rationale']}
""",
    language="text",
)

with st.expander("Data preview"):
    st.dataframe(df_engine.head(30), use_container_width=True)
