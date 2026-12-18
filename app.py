"""Mortgage approval: which model minimises expected cost?  (Streamlit)

Based on Case 3 (U.S. lender, cost-benefit analysis of a classification model).
Run locally:  streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core as c

st.set_page_config(page_title="Mortgage Model Selection Lab", layout="wide",
                   initial_sidebar_state="expanded")


def _theme_type() -> str:
    """'dark' (default, custom black theme) or 'light' when the user picks Light in Streamlit's Settings menu."""
    try:
        return "light" if st.context.theme.type == "light" else "dark"
    except Exception:
        return "dark"


THEME = _theme_type()
LIGHT = THEME == "light"
P = ({"bg": "#FFFFFF", "side": "#F4F6F9", "panel": "#F4F6F9", "ink": "#16202E", "head": "#0B1320", "muted": "#4A5568",
      "line": "#D5DAE1", "btn_line": "#9AA5B4", "accent": "#8A6A12", "grid": "#E3E7EC"} if LIGHT else
     {"bg": "#000000", "side": "#0A0D11", "panel": "#0F1318", "ink": "#E8ECF1", "head": "#F3F5F8", "muted": "#9AA5B4",
      "line": "#2A313B", "btn_line": "#3A4350", "accent": "#C8A24A", "grid": "#232A33"})
FONT = "Inter, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"

EXEC_CSS = f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, .stButton button, .stTabs [data-baseweb="tab"], input, textarea, label,
h1, h2, h3, h4, [data-testid="stMetricValue"] {{ font-family: {FONT} !important; }}
h1, h2, h3, h4 {{ font-weight: 600 !important; letter-spacing: 0.1px; color: {P['head']}; }}
h1 {{ border-bottom: 1px solid {P['line']}; padding-bottom: 0.45rem; }}
.stApp {{ background: {P['bg']}; color: {P['ink']}; }}
[data-testid="stSidebar"] {{ background: {P['side']}; border-right: 1px solid {P['line']}; }}
[data-testid="stHeader"] {{ background: {P['bg']}; }}
[data-testid="stMetricValue"] {{ font-weight: 600; }}
[data-testid="stMetricLabel"] {{ color: {P['muted']}; text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.72rem; }}
.stTabs [data-baseweb="tab-list"] {{ border-bottom: 1px solid {P['line']}; gap: 0.4rem; }}
.stTabs [data-baseweb="tab"] {{ color: {P['muted']}; font-weight: 500; }}
.stTabs [aria-selected="true"] {{ color: {P['head']}; }}
.stButton button {{ background: {P['panel']}; color: {P['head']}; border: 1px solid {P['btn_line']}; border-radius: 4px; font-weight: 500; }}
.stButton button:hover {{ border-color: {P['accent']}; color: {P['accent']}; background: {P['panel']}; }}
[data-testid="stAlert"], [data-testid="stAlertContainer"] {{ background: {P['panel']} !important; border: 1px solid {P['line']} !important; border-left: 3px solid {P['accent']} !important; border-radius: 4px; }}
[data-testid="stAlert"] *, [data-testid="stAlertContainer"] * {{ color: {P['ink']} !important; }}
[data-testid="stExpander"] {{ border: 1px solid {P['line']}; border-radius: 4px; background: {P['side']}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {P['line']}; }}
</style>"""
st.markdown(EXEC_CSS, unsafe_allow_html=True)

COLORS = {"lr": "#2B6CB0", "rf": "#1F9A8A", "gb": "#D9722E"} if LIGHT else {"lr": "#5B9BD5", "rf": "#2FB5A3", "gb": "#E8854A"}
FP_COLOR, FN_COLOR = ("#C53030", "#C98A12") if LIGHT else ("#E5534B", "#E0A030")
INK, MUTED, GRID = P["ink"], P["muted"], P["grid"]
CM_SCALE = [[0, "#DCE9F7"], [1, "#F3C6C9"]] if LIGHT else [[0, "#12263B"], [1, "#6B2A2E"]]
VLINE_IN, VLINE_OPT = ("#16202E", "#6B7280") if LIGHT else ("#E8ECF1", "#8B95A3")
NAMES = c.MODEL_NAMES


# ----------------------------------------------------------------------------- helpers
def usd(x: float) -> str:
    return f"${x / 1e6:,.2f}M" if abs(x) >= 1e6 else f"${x / 1e3:,.0f}K"


def show_fig(fig, phone: bool, axis_title: bool = False):
    """axis_title=True leaves extra room under the plot so the legend never covers the x-axis title."""
    bottom = (110 if axis_title else 70) if phone else (95 if axis_title else 60)
    fig.update_layout(template="plotly_white" if LIGHT else "plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=40, b=bottom), font=dict(size=12 if phone else 13, family=FONT, color=INK),
                      legend=dict(orientation="h", yanchor="top", y=-0.22 if not axis_title else -0.32, x=0))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    if axis_title:
        fig.update_xaxes(title_standoff=6)
    cfg = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", config=cfg)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=cfg)


def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


# ----------------------------------------------------------------------------- device gate
if "device" not in st.session_state:
    qp = st.query_params.get("device", "")
    if qp in ("smartphone", "laptop"):
        st.session_state.device = qp

if "device" not in st.session_state:
    st.title("Mortgage Model Selection Lab")
    st.write("Which model should a lender use to approve mortgages? Compare three models by **expected cost**, "
             "not just accuracy.")
    st.subheader("What device are you using?")
    st.caption("The layout is optimised for your screen. You can change this at any time. "
               "Appearance: open the menu at the top right, choose Settings, then Theme, to switch between light and dark.")
    a, b = st.columns(2)
    if a.button("Smartphone"):
        st.session_state.device = "smartphone"
        st.rerun()
    if b.button("Laptop / desktop"):
        st.session_state.device = "laptop"
        st.rerun()
    st.stop()

PHONE = st.session_state.device == "smartphone"

if PHONE:
    st.markdown(
        """<style>
        .block-container {max-width: 520px; padding: 3.2rem 0.7rem 3rem 0.7rem;}
        h1 {font-size: 1.45rem !important;} h2 {font-size: 1.2rem !important;} h3 {font-size: 1.05rem !important;}
        [data-testid="stMetricValue"] {font-size: 1.3rem;}
        .stTabs [data-baseweb="tab"] {padding: 0.4rem 0.6rem; font-size: 0.85rem;}
        </style>""", unsafe_allow_html=True)
else:
    st.markdown("<style>.block-container {padding-top: 1.6rem; max-width: 1250px;}</style>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- data & state
@st.cache_data(show_spinner=False)
def get_data():
    df = c.load_data()
    Xtr, Xte, ytr, yte = c.make_split(df)
    return df, Xtr, Xte, ytr, yte


df, Xtr, Xte, ytr, yte = get_data()

DEFAULTS = c.default_params()
for m, spec in c.HP_SPECS.items():
    for k, v in spec.items():
        st.session_state.setdefault(f"hp_{m}_{k}", v["default"])
st.session_state.setdefault("cost_fn", c.DEFAULT_COST_FN)
st.session_state.setdefault("cost_fp", c.DEFAULT_COST_FP)
st.session_state.setdefault("thr_mode", "Case rule: 0.50")
st.session_state.setdefault("thr_custom", 0.60)


def get_params(m: str) -> dict:
    return {k: st.session_state[f"hp_{m}_{k}"] for k in c.HP_SPECS[m]}


def reset_costs():
    st.session_state.cost_fn = c.DEFAULT_COST_FN
    st.session_state.cost_fp = c.DEFAULT_COST_FP


def reset_params(m: str):
    for k, v in c.HP_SPECS[m].items():
        st.session_state[f"hp_{m}_{k}"] = v["default"]


def apply_params(m: str, best: dict):
    for k, v in best.items():
        st.session_state[f"hp_{m}_{k}"] = v


@st.cache_resource(show_spinner=False, max_entries=60)
def get_fitted(m: str, params_key: tuple):
    return c.fit_model(m, dict(params_key), Xtr, ytr)


@st.cache_data(show_spinner=False, max_entries=60)
def run_tuning(m: str, thr: float, cf: float, cp: float):
    return c.tune_model(m, Xtr, ytr, thr, cf, cp, folds=5)


@st.cache_data(show_spinner=False, max_entries=120)
def run_cv(m: str, params_key: tuple, thr: float, cf: float, cp: float):
    return c.cv_cost(m, dict(params_key), Xtr, ytr, thr, cf, cp)


@st.cache_data(show_spinner=False, max_entries=60)
def run_perm(m: str, params_key: tuple):
    est = get_fitted(m, params_key)
    return c.permutation_importance_auc(est, Xte, yte)


def pkey(m: str) -> tuple:
    return tuple(sorted(get_params(m).items(), key=lambda kv: kv[0]))


# ----------------------------------------------------------------------------- header + controls
st.title("Mortgage Model Selection Lab")
st.caption("Which model should a lender trust? Compare three classifiers by **expected cost**, "
           "not just accuracy. Positive class = **approval** (1).")

top_l, top_r = st.columns([3, 1]) if not PHONE else (st.container(), st.container())
with top_r:
    other = "laptop" if PHONE else "smartphone"
    if st.button(f"Switch to {other} layout"):
        st.session_state.device = other
        st.rerun()

ctrl = st.expander("Costs and decision rule", expanded=False) if PHONE else st.sidebar
with ctrl:
    st.subheader("Costs of a wrong decision")
    st.number_input("False negative: deny a good applicant ($)", min_value=0, max_value=2_000_000,
                    step=5_000, key="cost_fn")
    st.number_input("False positive: approve an applicant who defaults ($)", min_value=0, max_value=3_000_000,
                    step=5_000, key="cost_fp")
    st.button("Reset to case values ($85K / $255K)", on_click=reset_costs)
    cost_fn, cost_fp = float(st.session_state.cost_fn), float(st.session_state.cost_fp)
    opt_thr = c.optimal_threshold(cost_fn, cost_fp) if (cost_fn + cost_fp) > 0 else 0.5
    st.subheader("Decision rule")
    st.radio("Approve when P(approval) is at least…",
             ["Case rule: 0.50", "Cost-optimal threshold", "Custom"], key="thr_mode",
             help="Cost-optimal = C_FP / (C_FP + C_FN). It assumes the model's probabilities are well calibrated.")
    if st.session_state.thr_mode == "Custom":
        st.slider("Custom threshold", 0.05, 0.95, step=0.01, key="thr_custom")
    thr = {"Case rule: 0.50": 0.5, "Cost-optimal threshold": opt_thr,
           "Custom": float(st.session_state.thr_custom)}[st.session_state.thr_mode]
    st.info(f"Threshold in use: **{thr:.2f}**  \nCost-optimal for these costs: **{opt_thr:.2f}**")
    if not PHONE:
        st.caption("Data: 506 applications, 70/30 stratified split (seed 123), inputs standardised. "
                   "Cost is measured on the TEST set, as in the case. "
                   "Appearance: menu at the top right, Settings, Theme (light or dark).")

# ----------------------------------------------------------------------------- compute everything for current settings
MODELS = ["lr", "rf", "gb"]
fitted = {m: get_fitted(m, pkey(m)) for m in MODELS}
p_te = {m: fitted[m].predict_proba(Xte)[:, 1] for m in MODELS}
p_tr = {m: fitted[m].predict_proba(Xtr)[:, 1] for m in MODELS}
met_te = {m: c.metrics_for(yte, p_te[m], thr, cost_fn, cost_fp) for m in MODELS}
met_tr = {m: c.metrics_for(ytr, p_tr[m], thr, cost_fn, cost_fp) for m in MODELS}
naive = c.naive_policies(yte, cost_fn, cost_fp)
best_naive_name, best_naive_cost = min(naive.items(), key=lambda kv: kv[1])
boot = c.bootstrap_costs(yte, p_te, {m: thr for m in MODELS}, cost_fn, cost_fp)
boot_mat = np.vstack([boot[m] for m in MODELS])            # models x resamples
is_min = (boot_mat == boot_mat.min(axis=0)).astype(float)
p_cheapest = dict(zip(MODELS, (is_min / is_min.sum(axis=0)).mean(axis=1)))
best_m = min(MODELS, key=lambda m: met_te[m]["Cost"])


def fit_flag(m: str) -> str:
    gap = met_tr[m]["AUC-ROC"] - met_te[m]["AUC-ROC"]
    if met_te[m]["AUC-ROC"] < 0.65:
        return "Possible underfitting"
    if gap > 0.15:
        return "Possible overfitting"
    return "OK"


tabs = st.tabs(["Compare", "Tune", "Applicant", "Drivers", "Data", "Notes"] if not PHONE
               else ["Compare", "Tune", "Applicant", "Drivers", "Data", "Notes"])

# ============================================================================= COMPARE
with tabs[0]:
    st.subheader("Which model costs the least?")
    benefit = best_naive_cost - met_te[best_m]["Cost"]
    n_te = len(yte)
    if p_cheapest[best_m] < 0.70:
        verdict = (f"**{NAMES[best_m]}** has the lowest test cost ({usd(met_te[best_m]['Cost'])}), but it is the cheapest "
                   f"in only {p_cheapest[best_m]:.0%} of bootstrap resamples. **Treat the models as a statistical tie** "
                   f"and prefer the simplest, most transparent one.")
    else:
        verdict = (f"**{NAMES[best_m]}** has the lowest test cost ({usd(met_te[best_m]['Cost'])}) and is the cheapest in "
                   f"{p_cheapest[best_m]:.0%} of bootstrap resamples.")
    st.success(verdict)
    k1, k2, k3 = st.columns(3) if not PHONE else (st.container(), st.container(), st.container())
    k1.metric("Lowest test cost", usd(met_te[best_m]["Cost"]), help=f"{n_te} test applications")
    k2.metric(f"Best no-model policy ({best_naive_name.lower()})", usd(best_naive_cost))
    k3.metric("Expected benefit of the model", usd(benefit),
              delta=f"{benefit / best_naive_cost:.0%} lower cost" if best_naive_cost else None)

    st.markdown("#### Performance and cost (TEST set)")
    rows = []
    for m in MODELS:
        cvm, cvse = run_cv(m, pkey(m), thr, cost_fn, cost_fp)
        t = met_te[m]
        rows.append({
            "Model": NAMES[m], "Accuracy": t["Accuracy"], "Precision": t["Precision"], "Recall": t["Recall"],
            "F1": t["F1"], "AUC-ROC": t["AUC-ROC"], "False pos.": t["FP"], "False neg.": t["FN"],
            "Test cost ($M)": t["Cost"] / 1e6, "Cost / 100 apps ($M)": t["Cost"] / n_te * 100 / 1e6,
            "Chance cheapest": p_cheapest[m], "CV cost / app ($K)": cvm / 1e3, "Fit check": fit_flag(m),
        })
    tbl = pd.DataFrame(rows)
    if PHONE:
        short = tbl[["Model", "Precision", "Recall", "F1", "AUC-ROC", "Test cost ($M)", "Chance cheapest"]]
        show_df(short, column_config={
            c_: st.column_config.NumberColumn(format="%.3f") for c_ in ["Precision", "Recall", "F1", "AUC-ROC"]} |
            {"Test cost ($M)": st.column_config.NumberColumn(format="%.2f"),
             "Chance cheapest": st.column_config.NumberColumn(format="percent")})
        with st.expander("More columns"):
            show_df(tbl[["Model", "Accuracy", "False pos.", "False neg.", "Cost / 100 apps ($M)",
                         "CV cost / app ($K)", "Fit check"]])
    else:
        show_df(tbl, column_config={
            **{c_: st.column_config.NumberColumn(format="%.3f") for c_ in ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]},
            "Test cost ($M)": st.column_config.NumberColumn(format="%.2f"),
            "Cost / 100 apps ($M)": st.column_config.NumberColumn(format="%.2f"),
            "CV cost / app ($K)": st.column_config.NumberColumn(format="%.1f"),
            "Chance cheapest": st.column_config.NumberColumn(format="percent"),
        })
    st.caption("Because a false positive costs more than a false negative, **precision** (how many approvals are good) "
               "matters more than recall here. 'Chance cheapest' = share of 1,000 bootstrap resamples of the test set in "
               "which the model has the lowest cost. 'CV cost' = 5-fold cross-validated cost per applicant on the training data.")

    # ---- cost breakdown
    if PHONE:
        labels = ["Logistic", "Forest", "Boosting", "Approve all", "Deny all"]
    else:
        labels = [NAMES[m] for m in MODELS] + list(naive.keys())
    fp_costs = [met_te[m]["FP"] * cost_fp / 1e6 for m in MODELS] + [(int((yte == 0).sum()) * cost_fp) / 1e6, 0]
    fn_costs = [met_te[m]["FN"] * cost_fn / 1e6 for m in MODELS] + [0, (int((yte == 1).sum()) * cost_fn) / 1e6]
    fig = go.Figure()
    fig.add_bar(name="False positives (bad approvals)", x=labels, y=fp_costs, marker_color=FP_COLOR)
    fig.add_bar(name="False negatives (lost good clients)", x=labels, y=fn_costs, marker_color=FN_COLOR)
    fig.update_layout(barmode="stack", title="Expected cost on the test set ($M)", yaxis_title="$ millions",
                      height=330 if PHONE else 400)
    show_fig(fig, PHONE)

    # ---- confusion matrices
    st.markdown("#### Confusion matrices (TEST)")
    st.caption("Rows = predicted, columns = actual (1 = approved, 0 = not approved), as in the case. Red cells are the costly errors.")
    cm_cols = st.columns(3) if not PHONE else [st.container() for _ in MODELS]

    def cm_fig(met, title):
        z = [[0, 1], [1, 0]]
        text = [[f"TP<br><b>{met['TP']}</b>", f"FP<br><b>{met['FP']}</b><br>{usd(met['FP'] * cost_fp)}"],
                [f"FN<br><b>{met['FN']}</b><br>{usd(met['FN'] * cost_fn)}", f"TN<br><b>{met['TN']}</b>"]]
        f = go.Figure(go.Heatmap(z=z, x=["Actual 1", "Actual 0"],
                                 y=["Pred 1", "Pred 0"], text=text, texttemplate="%{text}",
                                 colorscale=CM_SCALE, showscale=False, xgap=3, ygap=3))
        f.update_yaxes(autorange="reversed")
        f.update_layout(title=title, height=260 if PHONE else 290)
        return f

    for col, m in zip(cm_cols, MODELS):
        with col:
            show_fig(cm_fig(met_te[m], NAMES[m]), PHONE)

    # ---- over/underfitting
    st.markdown("#### Overfitting / underfitting check (train vs test)")
    fit_rows = [{"Model": NAMES[m], "Train accuracy": met_tr[m]["Accuracy"], "Test accuracy": met_te[m]["Accuracy"],
                 "Train AUC": met_tr[m]["AUC-ROC"], "Test AUC": met_te[m]["AUC-ROC"],
                 "AUC gap": met_tr[m]["AUC-ROC"] - met_te[m]["AUC-ROC"], "Verdict": fit_flag(m)} for m in MODELS]
    show_df(pd.DataFrame(fit_rows), column_config={
        c_: st.column_config.NumberColumn(format="%.3f") for c_ in
        ["Train accuracy", "Test accuracy", "Train AUC", "Test AUC", "AUC gap"]})
    st.caption("A large gap (> 0.15 AUC) means the model memorised the training data. Tree ensembles often reach train AUC ≈ 1.0, "
               "so judge them on the test and cross-validated numbers, and use the Tune tab to simplify them.")

    # ---- ROC and cost vs threshold
    roc_col, thr_col = st.columns(2) if not PHONE else (st.container(), st.container())
    with roc_col:
        f = go.Figure()
        for m in MODELS:
            fpr, tpr = c.roc_points(yte, p_te[m])
            f.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{NAMES[m]} (AUC {met_te[m]['AUC-ROC']:.2f})",
                          line=dict(color=COLORS[m], width=3))
        f.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#9ca3af", dash="dash"), name="Chance",
                      showlegend=False)
        f.update_layout(title="ROC curves (test)", xaxis_title="False positive rate", yaxis_title="True positive rate",
                        height=360 if PHONE else 400)
        show_fig(f, PHONE, axis_title=True)
    with thr_col:
        f = go.Figure()
        for m in MODELS:
            g, cst = c.cost_curve(yte, p_te[m], cost_fn, cost_fp)
            f.add_scatter(x=g, y=cst / 1e6, mode="lines", name=NAMES[m], line=dict(color=COLORS[m], width=3))
        f.add_vline(x=thr, line_dash="solid", line_color=VLINE_IN, annotation_text=f"in use {thr:.2f}",
                    annotation_position="top left")
        if abs(opt_thr - thr) > 0.005:
            f.add_vline(x=opt_thr, line_dash="dot", line_color=VLINE_OPT, annotation_text=f"optimal {opt_thr:.2f}",
                        annotation_position="top right")
        f.update_layout(title="Test cost by approval threshold", xaxis_title="Approval threshold",
                        yaxis_title="Cost ($M)", height=360 if PHONE else 400)
        show_fig(f, PHONE, axis_title=True)
    st.caption("The theoretical best threshold only holds if the probabilities are calibrated. On a small test set the "
               "empirical minimum can sit elsewhere, which is a teaching point in itself.")

# ============================================================================= TUNE
with tabs[1]:
    st.subheader("Fine-tune each model")
    st.write("Change up to **three hyperparameters per model**. Charts and tables update automatically. "
             "Use **Find optimal parameters** to search for the settings with the lowest expected cost.")
    st.caption(f"The search uses 5-fold cross-validation on the training data only and minimises the expected cost "
               f"per applicant at the threshold in use ({thr:.2f}) with your costs. The test set is never used for tuning.")
    for m in MODELS:
        with st.expander(f"{NAMES[m]}", expanded=(m == "lr" and not PHONE)):
            for k, spec in c.HP_SPECS[m].items():
                key = f"hp_{m}_{k}"
                if all(isinstance(o, str) for o in spec["options"]):
                    st.selectbox(spec["label"], spec["options"], key=key, help=spec["help"])
                else:
                    st.select_slider(spec["label"], options=spec["options"], key=key, help=spec["help"])
            b1, b2 = st.columns(2)
            b1.button("Reset to defaults", key=f"reset_{m}", on_click=reset_params, args=(m,))
            if b2.button("Find optimal parameters", key=f"find_{m}"):
                with st.spinner(f"Searching {NAMES[m]} settings…"):
                    st.session_state[f"opt_{m}"] = run_tuning(m, round(thr, 4), cost_fn, cost_fp) + (round(thr, 4),)
            opt = st.session_state.get(f"opt_{m}")
            if opt:
                best, score, res, thr_used = opt
                st.success("Best settings found: " + ", ".join(f"**{k}** = {v}" for k, v in best.items()) +
                           f"  \nCross-validated cost per applicant: **{usd(score)}** (threshold {thr_used:.2f})")
                if thr_used != round(thr, 4):
                    st.warning("These results were found at a different threshold or cost setting. Run the search again.")
                st.button("Apply these settings", key=f"apply_{m}", on_click=apply_params, args=(m, best))
                show_df(res.head(5).rename(columns={"cv_cost_per_applicant": "CV cost / applicant ($)"}),
                        column_config={"CV cost / applicant ($)": st.column_config.NumberColumn(format="$%.0f")})
                if len(res) > 1:
                    gap = res["cv_cost_per_applicant"].iloc[1] - res["cv_cost_per_applicant"].iloc[0]
                    st.caption(f"The best setting beats the second best by only {usd(gap)} per applicant. "
                               "Small gaps mean the choice is not critical.")
    st.info("After changing settings, return to **Compare** to see the effect on cost, precision, recall, F1 and AUC.")

# ============================================================================= APPLICANT
with tabs[2]:
    st.subheader("Try a single applicant")
    st.caption("Amounts are in the dataset's currency units (see the Data tab). Defaults are dataset medians and most common values.")
    med = df[["Applicant_Income", "Coapplicant_Income", "Loan_Amount"]].median()
    a1, a2 = st.columns(2) if not PHONE else (st.container(), st.container())
    with a1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        deps = st.selectbox("Dependents", ["0", "1", "2", "3+"], index=2)
        edu = st.selectbox("Education", ["Graduate", "Not Graduate"])
        area = st.selectbox("Area", ["Semiurban", "Urban", "Rural"])
    with a2:
        inc = st.number_input("Applicant income", min_value=0, value=int(med["Applicant_Income"]), step=10_000)
        coinc = st.number_input("Coapplicant income", min_value=0, value=int(med["Coapplicant_Income"]), step=10_000)
        loan = st.number_input("Loan amount", min_value=0, value=int(med["Loan_Amount"]), step=500_000)
        term = st.select_slider("Term (months)", options=[36, 60, 84, 120, 180, 240, 300, 360, 480], value=360)
        credit = st.selectbox("Credit history (1 = good)", [1, 0])
    applicant = pd.DataFrame([{"Gender": gender, "Married": married, "Dependents": deps, "Education": edu,
                               "Area": area, "Applicant_Income": inc, "Coapplicant_Income": coinc,
                               "Loan_Amount": loan, "Term": term, "Credit_History": credit}])[c.CAT_COLS + c.NUM_COLS]
    out = []
    for m in MODELS:
        p = float(fitted[m].predict_proba(applicant)[:, 1][0])
        e_approve, e_deny = (1 - p) * cost_fp, p * cost_fn
        out.append({"Model": NAMES[m], "P(approval)": p,
                    f"Decision at {thr:.2f}": "Approve" if p >= thr else "Deny",
                    "Expected cost if approved": e_approve, "Expected cost if denied": e_deny,
                    "Cheaper action": "Approve" if e_approve < e_deny else "Deny"})
    show_df(pd.DataFrame(out), column_config={
        "P(approval)": st.column_config.NumberColumn(format="%.3f"),
        "Expected cost if approved": st.column_config.NumberColumn(format="$%.0f"),
        "Expected cost if denied": st.column_config.NumberColumn(format="$%.0f")})
    st.caption("Expected cost if approved = P(bad) × false-positive cost. Expected cost if denied = P(good) × false-negative "
               "cost. Approve when the first is smaller, which is the same as P(approval) > C_FP / (C_FP + C_FN).")

# ============================================================================= DRIVERS
with tabs[3]:
    st.subheader("What drives the decision?")
    pick = st.selectbox("Model", [NAMES[m] for m in MODELS], index=0) if PHONE else None
    show_models = [m for m in MODELS if (not PHONE or NAMES[m] == pick)]
    imp_cols = st.columns(len(show_models)) if not PHONE else [st.container()]
    for col, m in zip(imp_cols, show_models):
        with col:
            imp = run_perm(m, pkey(m)).sort_values("AUC drop")
            f = go.Figure(go.Bar(x=imp["AUC drop"], y=imp["Variable"], orientation="h", marker_color=COLORS[m]))
            f.update_layout(title=f"{NAMES[m]}", height=340 if PHONE else 380,
                            xaxis_title="Drop in test AUC")
            show_fig(f, PHONE, axis_title=True)
    st.caption("Permutation importance on the test set: how much the model's AUC falls when one variable is shuffled. "
               "It is on the same scale for all three models.")
    lr_est = fitted["lr"]
    coefs = pd.DataFrame({"Feature": c.feature_names(lr_est), "Coefficient": lr_est.named_steps["clf"].coef_[0]})
    coefs["Feature"] = coefs["Feature"].str.replace("cat__", "").str.replace("num__", "")
    coefs = coefs.reindex(coefs["Coefficient"].abs().sort_values().index)
    f = go.Figure(go.Bar(x=coefs["Coefficient"], y=coefs["Feature"], orientation="h",
                         marker_color=np.where(coefs["Coefficient"] >= 0, COLORS["lr"], FP_COLOR)))
    f.update_layout(title="Logistic regression: standardised coefficients (blue raises approval)",
                    height=420 if PHONE else 460)
    show_fig(f, PHONE, axis_title=False)
    rate = df.groupby("Credit_History")["Status"].agg(["mean", "count"]).reset_index()
    st.markdown("**Approval rate by credit history in the data**")
    show_df(rate.rename(columns={"Credit_History": "Credit history", "mean": "Approval rate", "count": "Applications"}),
            column_config={"Approval rate": st.column_config.NumberColumn(format="percent")})

# ============================================================================= DATA
with tabs[4]:
    st.subheader("Data dictionary")
    desc = {
        "Gender": ("Gender of the applicant", "Category", "Male, Female"),
        "Married": ("Whether the applicant is married", "Category", "Yes, No"),
        "Dependents": ("Number of dependents", "Category", "0, 1, 2, 3+"),
        "Education": ("Applicant's education level", "Category", "Graduate, Not Graduate"),
        "Applicant_Income": ("Income of the primary applicant (per year)", "Number", "currency units"),
        "Coapplicant_Income": ("Income of the co-applicant (per year)", "Number", "currency units"),
        "Loan_Amount": ("Loan amount requested", "Number", "currency units"),
        "Term": ("Loan repayment term in months", "Number", "e.g. 120, 180, 360"),
        "Credit_History": ("Prior credit behaviour", "Binary", "1 = good, 0 = bad or none"),
        "Area": ("Residential area of the applicant", "Category", "Urban, Semiurban, Rural"),
        "Status": ("TARGET: whether the loan was approved", "Binary", "1 = approved, 0 = not approved"),
    }
    rows = []
    for v, (d, t, vals) in desc.items():
        if t == "Number":
            s = df[v]
            summ = f"min {s.min():,.0f} · median {s.median():,.0f} · max {s.max():,.0f}"
        else:
            vc = df[v].value_counts()
            summ = " · ".join(f"{i}: {n}" for i, n in vc.items())
        rows.append({"Variable": v, "Description": d, "Type": t, "Values": vals, "In this data": summ})
    show_df(pd.DataFrame(rows), height=425)
    st.caption(f"{len(df)} applications, no missing values. Approval rate {df['Status'].mean():.0%}. "
               f"Training set {len(Xtr)} rows, test set {len(Xte)} rows (stratified, seed {c.SEED}).")
    st.warning("Units: the file's income and loan values are on a larger scale than the case's $160K income / $450K loan "
               "baseline (median loan here is about 12 million units). Use the dataset's own scale when you test an applicant.")
    with st.expander("Preview the data"):
        show_df(df.head(25))

# ============================================================================= NOTES
with tabs[5]:
    st.subheader("How to read this app")
    st.markdown(
        f"""
**The decision problem.** Approving a borrower who later defaults (false positive) costs **${c.DEFAULT_COST_FP:,}**.
Denying a creditworthy borrower (false negative) costs **${c.DEFAULT_COST_FN:,}** (case values, present value of a 30-year
mortgage). You can change both in the controls.

**Why not just accuracy?** The two errors are not equally expensive. With these costs, approving only pays when
P(good) > 255 / (255 + 85) = **0.75**, the same critical ratio as the newsvendor problem.

**What the app shows**
- *Compare*: accuracy, precision, recall, F1, AUC-ROC, confusion matrices, expected cost, and the benefit over simply denying everyone.
- *Tune*: up to three hyperparameters per model, plus a cost-based search for good settings.
- *Applicant*: expected cost of approving or denying one applicant.
- *Drivers*: which variables matter most.

**Honest limits**
- The label is a **past approval decision**, not observed repayment. A model learns the old process, including its biases.
- 506 applications is small. The test set has {len(yte)} rows, so costs move by millions with a few errors. The bootstrap
  column shows how much to trust a ranking.
- Gender and marital status appear in the data. Lenders cannot use some attributes like these in real credit decisions.
- Cost values are case assumptions. Change them and see how the best model changes.
- Educational use only. Not a credit decision tool.
""")
