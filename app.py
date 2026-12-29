"""Interactive review of fictional profiles and the archived threshold experiment."""

import pandas as pd
import streamlit as st
from engine import EXAMPLES, HIGH, MODELS, ROOT, SPEC, example, explanation, review
from visuals import pdf_report, waterfall

st.set_page_config(page_title="Bank churn | Profile review", page_icon="◈", layout="wide")
st.markdown(
    """
<style>
.block-container {max-width:1190px;padding-top:3.3rem;padding-bottom:2rem}
[data-testid="stVerticalBlockBorderWrapper"],div[data-testid="stVerticalBlock"][data-border="true"] {
 background:#fff;border-color:#d9e4e9;border-radius:16px}
.probabilities {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:6px 0 0}
.estimate {padding:12px 16px;border:1px solid #d9e4e9;border-radius:12px;background:#f7fafc}
.estimate.selected {background:#edf9f6;border-color:#62b8a8}
.estimate .name {font-size:.94rem;font-weight:650;color:#15364b}
.estimate .active {font-size:.67rem;font-weight:710;letter-spacing:.06em;color:#016556}
.estimate .value {font-size:1.88rem;letter-spacing:-.03em;font-weight:700;color:#14354b}
.estimate.selected .value {color:#006458}
.estimate .basis {color:#415b6e;font-size:.8rem;line-height:1.32}
@media(max-width:530px){.probabilities{gap:8px}.estimate{padding:10px}.estimate .value{font-size:1.6rem}
.estimate .row{gap:3px}.estimate .active{font-size:.58rem}.estimate .name{font-size:.86rem}}
.study {letter-spacing:.14em;font-size:.73rem;font-weight:730;color:#006d64;margin-top:8px}
.page-title {font-size:clamp(1.65rem,3vw,2.25rem);font-weight:720;letter-spacing:-.04em;line-height:1.14;
 margin:7px 0 9px;color:#122f44}
.panel {font-weight:700;font-size:1.12rem;letter-spacing:-.02em;margin:1px 0 2px}
.score {background:#113448;border-radius:16px;padding:21px 25px;margin-bottom:14px;color:white}
.score .eyebrow{font-size:.73rem;font-weight:700;letter-spacing:.11em;color:#a9dcd9}
.score .big{font-size:2.55rem;line-height:1.2;font-weight:650;letter-spacing:-.04em}
.score .percent{color:#80e6d1;font-size:2.05rem;font-weight:650;line-height:1.45}
.score .hint{color:#e1f1f4;font-size:.85rem;line-height:1.4;margin-top:9px}
.score .tag{font-size:.88rem;background:#d5f3ec;color:#0c514b;border-radius:7px;
 padding:5px 11px;font-weight:650}
.row{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.scale{position:relative;height:7px;background:#537081;margin:15px 0 8px;border-radius:10px}
.scale .bar{background:#69d9c6;height:100%;border-radius:10px}
.scale .tick{position:absolute;width:2px;top:-4px;bottom:-4px;background:white}
.small{font-size:.77rem;color:#c0d7df}
[data-testid="stMetricValue"] {font-size:1.6rem}
</style>""",
    unsafe_allow_html=True,
)


def heading(s):
    st.markdown(f'<div class="panel">{s}</div>', unsafe_allow_html=True)


def load_case(label):
    for field, value in example(label).items():
        st.session_state[field] = value


def number(key, label):
    floating = key in ("Balance", "EstimatedSalary")
    cast = float if floating else int
    lo, hi = map(cast, SPEC["bounds"][key])
    return st.number_input(
        label,
        lo,
        hi,
        value=None,
        step=100.0 if floating else 1,
        key=key,
        help=f"Observed range {lo:,} to {hi:,}.",
    )


def profile_panel():
    with st.container(border=True):
        heading("Customer profile")
        st.caption("Load an example or edit any field to update the review.")
        for col, name in zip(st.columns(3), EXAMPLES):
            col.button(name, width="stretch", on_click=load_case, args=(name,))
        a, b = st.columns(2)
        with a:
            st.selectbox("Geography", SPEC["categorical"]["Geography"], key="Geography")
            number("Age", "Age (years)")
            number("Tenure", "Tenure (years)")
            st.selectbox(
                "Active member",
                [0, 1],
                format_func=lambda i: ["No", "Yes"][i],
                key="IsActiveMember",
            )
        with b:
            st.selectbox("Gender", SPEC["categorical"]["Gender"], key="Gender")
            number("CreditScore", "Credit score")
            number("NumOfProducts", "Products")
            st.selectbox(
                "Credit card", [0, 1], format_func=lambda i: ["No", "Yes"][i], key="HasCrCard"
            )
        number("Balance", "Balance")
        number("EstimatedSalary", "Estimated salary")
        st.caption("Amounts use the original dataset units. No currency is assumed.")
    return {k: st.session_state[k] for k in SPEC["columns"]}


def estimate_card(result, selected):
    est = result.estimate
    if est.clipped:
        basis = "Beyond the fitted range · endpoint estimate"
    elif est.observations is None:
        basis = "Between two score groups · interpolated"
    else:
        basis = f"{est.exits:,} exits in {est.observations:,} records"
    marker = '<span class="active">SELECTED</span>' if selected else ""
    state = " selected" if selected else ""
    return (
        f'<div class="estimate{state}"><div class="row"><span class="name">'
        f"{result.model.label}</span>{marker}</div>"
        f'<div class="value">{est.probability:.2%}</div>'
        f'<div class="basis">{basis}</div></div>'
    )


def probability_panel(reviews, selected):
    with st.container(border=True):
        heading("Calibrated churn probability")
        cards = "".join(estimate_card(r, key == selected) for key, r in reviews.items())
        st.markdown(f'<div class="probabilities">{cards}</div>', unsafe_allow_html=True)
        st.caption(
            "Estimates for this profile based on historical exit rates at similar scores. The data specify no time horizon."
        )
        with st.expander("Why are the percentages different?"):
            st.write(
                "The raw score gives extra weight to exits during training. Its percentage is the same number multiplied by 100. "
                "Only this raw score determines the review flag."
            )
            st.write(
                "For each model, isotonic regression groups similar out-of-fold scores from 8,000 development records. "
                "Each group uses the share of those records that exited. Between groups, the estimate is interpolated. "
                "Scores outside the fitted range use the closest endpoint."
            )
            st.write(
                "The estimate describes a group. Even 0% or 100% cannot guarantee an individual outcome."
            )


def score_panel(result, reviews, selected):
    cut = result.model.cutoff
    title = "Flagged for review" if result.flagged else "Below cutoff"
    st.markdown(
        f"""
    <div class="score"><div class="row">
    <div><div class="eyebrow">RAW CHURN SCORE</div><div class="big">{result.score:.4f}</div></div>
    <div><div class="eyebrow">SCORE AS %</div><div class="percent">{result.score:.2%}</div></div>
    <span class="tag">{title}</span></div>
    <div class="scale"><div class="bar" style="width:{result.score * 100:.4f}%"></div>
    <div class="tick" style="left:{cut * 100:g}%"></div></div>
    <div class="row small"><span>0.00</span><span>Review cutoff {cut:.2f} ({cut:.0%})</span><span>1.00</span></div>
    <div class="hint">{result.model.label} model · {result.band} band &nbsp; / &nbsp; Both numbers above show the raw score. Only the raw score determines the review flag.</div></div>""",
        unsafe_allow_html=True,
    )
    probability_panel(reviews, selected)
    with st.container(border=True):
        heading("Suggested review")
        for entry in result.suggestions:
            st.markdown(f"**{entry['Recommendation_ID']}**  \n{entry['Recommendation']}")
            if entry["Positive_Share"] is not None:
                st.caption(
                    f"{entry['Trigger']} accounts for {entry['Positive_Share']:.1%} of the positive margin contributions."
                )
            elif result.flagged:
                st.caption("No feature met both the attribution and account conditions.")
        with st.expander("How the rules work"):
            st.write(
                f"At {cut:.2f} or above, the rules consider the three largest positive inputs. "
                "Each needs at least 10% of the positive total and a matching profile condition. "
                f"The high band starts at {HIGH:.2f}. These are review conventions. "
                "No action has been shown to prevent an exit."
            )


def explore(model_key):
    active = MODELS[model_key]
    heading("Holdout comparison")
    summary = pd.read_csv(ROOT / "reports/audit/model_comparison.csv")
    selected = summary[summary["default"]].copy()
    selected["model"] = selected.model.str.title()
    st.table(
        selected[["model", "cutoff", "reviews", "tp", "fp", "fn", "precision", "recall", "f1"]]
        .rename(
            columns={
                "model": "Model",
                "cutoff": "Cutoff",
                "reviews": "Reviews",
                "tp": "TP",
                "fp": "FP",
                "fn": "FN",
                "precision": "Precision",
                "recall": "Recall",
                "f1": "F1",
            }
        )
        .style.format(
            {"Cutoff": "{:.2f}", "Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}
        )
    )
    st.caption(
        "Same 2,000 records, including 407 exits. TP = exits flagged, FP = non-exits flagged, FN = missed exits. This sample was reused."
    )
    heading(f"{active.label} · Threshold experiment")
    st.write(
        "Explore archived out-of-fold predictions for 8,000 development records. "
        "This control leaves the profile cutoff unchanged."
    )
    grid = pd.read_csv(ROOT / "reports" / f"{active.report_prefix}_grid.csv")
    data = grid[grid.Method == "Raw_Weighted_XGBoost"].set_index("Threshold")
    cut = st.select_slider(
        "Raw cutoff",
        options=list(data.index),
        value=active.cutoff,
        key=f"grid_{model_key}",
        format_func=lambda x: f"{x:.2f}",
    )
    row = data.loc[cut]
    for col, (name, val) in zip(
        st.columns(4),
        [
            ("Reviews", f"{row.TP + row.FP:,.0f}"),
            ("Precision", f"{row.Precision:.3f}"),
            ("Recall", f"{row.Recall:.3f}"),
            ("F1", f"{row.F1:.3f}"),
        ],
    ):
        col.metric(name, val)
    st.line_chart(
        data[["Precision", "Recall", "F1"]], color=["#225988", "#AC4822", "#00796E"], height=285
    )
    st.caption(
        f"At this cutoff the model catches {row.TP:,.0f} exits, misses {row.FN:,.0f} and flags {row.FP:,.0f} non-exits."
    )
    heading(f"{active.label} · Calibration experiment")
    st.table(
        pd.read_csv(ROOT / "reports" / f"{active.report_prefix}_calibration.csv")
        .iloc[:, :6]
        .replace(
            {
                "Raw_Weighted_XGBoost": "Raw",
                "Sigmoid_Calibrated": "Sigmoid",
                "Isotonic_Calibrated": "Isotonic",
            }
        )
        .rename(
            columns={
                "Brier_Score": "Brier",
                "Log_Loss": "Log loss",
                "ECE_10_Bins": "ECE",
                "ROC_AUC": "AUC",
                "Average_Precision": "AP",
            }
        )
        .round(4)
    )
    st.caption(
        "Five outer-fold means. Isotonic calibration had the lowest mean Brier score for each model. "
        "The review cutoffs apply only to raw scores."
    )
    heading("Probability estimates on the reused holdout")
    st.caption(
        "Each displayed curve was fitted to 8,000 out-of-fold raw scores. These checks use the same 2,000 holdout records for both models."
    )
    audit = pd.read_csv(ROOT / "reports/audit/probability_audit.csv")
    st.table(
        audit.rename(
            columns={
                "model": "Model",
                "scale": "Scale",
                "rows": "Records",
                "brier": "Brier",
                "ece": "ECE",
            }
        ).style.format({"Brier": "{:.4f}", "ECE": "{:.4f}", "Records": "{:,}"})
    )
    st.caption(
        "Lower is better for both metrics. Brier is the mean squared probability error. ECE measures the weighted gap between predictions and observed rates across ten bins."
    )


st.markdown(
    '<div class="study">RETAIL BANKING &nbsp; / &nbsp; MODEL STUDY</div>'
    '<div class="page-title">Bank customer churn</div>',
    unsafe_allow_html=True,
)
st.caption(
    "Research prototype for fictional profiles only. Do not enter real customer data or automate outreach."
)
model_key = st.radio(
    "Choose a fitted model",
    list(MODELS),
    format_func=lambda key: (
        f"{MODELS[key].label} · {MODELS[key].cutoff:.2f} ({MODELS[key].cutoff:.0%})"
    ),
    horizontal=True,
    key="active_model",
)
profile, study = st.tabs(["Profile review", "Study results"])
with profile:
    if "Age" not in st.session_state:
        load_case("Case B")
    left, right = st.columns([0.42, 0.58], gap="medium")
    with left:
        record = profile_panel()
    with right:
        try:
            frame = pd.DataFrame([record])
            reviews = {key: review(frame, key)[0] for key in MODELS}
            result = reviews[model_key]
        except (ValueError, TypeError) as exc:
            st.error(f"Check the profile fields. {exc}")
        else:
            score_panel(result, reviews, model_key)
            with st.container(border=True):
                heading("What moved the score?")
                st.caption(
                    "TreeSHAP shows how inputs raised or lowered the raw margin. These contributions do not identify causes."
                )
                st.pyplot(waterfall(result), width="stretch")
                with st.expander("View all 13 model inputs"):
                    st.table(
                        explanation(record, result).style.format(
                            {"Value": "{:,.2f}", "SHAP (margin)": "{:+.4f}"}
                        )
                    )
                    st.caption(
                        "Geography and gender use one-hot indicators. A value of 1 means the category applies."
                    )
            st.download_button(
                "Download profile review (PDF)",
                pdf_report(record, result, reviews),
                f"profile-review-{model_key}.pdf",
                "application/pdf",
                type="primary",
                width="stretch",
            )
with study:
    explore(model_key)
