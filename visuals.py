"""Small, print-friendly figures for the Streamlit review screen."""

from io import BytesIO

from engine import HIGH, explanation
from matplotlib.figure import Figure

INK, TEAL, RUST = "#153348", "#00796E", "#A7492C"


def waterfall(result, compact=False):
    ordered = sorted(result.contributions.items(), key=lambda p: abs(p[1]), reverse=True)
    data = ordered[:5] + [("Other 8 inputs", sum(x[1] for x in ordered[5:]))]
    fig = Figure(figsize=(6.2, 3.05 if compact else 3.4), layout="constrained")
    ax = fig.subplots()
    start = result.baseline
    positions = [start]
    for _, delta in data:
        positions.append(positions[-1] + delta)
    span = max(max(positions) - min(positions), 0.2)
    for i, (name, delta) in enumerate(data):
        end = start + delta
        color = TEAL if delta >= 0 else RUST
        ax.barh(i, delta, left=start, height=0.57, color=color)
        ax.plot([end, end], [i + 0.285, i + 0.715], ls=":", lw=0.9, color="#7993A3")
        ax.text(
            max(start, end) + 0.022 * span, i, f"{delta:+.2f}", va="center", fontsize=9, color=color
        )
        start = end
    ax.set_yticks(range(len(data)), [s for s, _ in data])
    ax.set_ylim(len(data) - 0.3, -0.8)
    ax.set_xlim(min(positions) - 0.05 * span, max(positions) + 0.25 * span)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=INK, length=0, pad=5, labelsize=9)
    ax.axvline(result.baseline, ls="--", color="#90A5AF", lw=1, zorder=0)
    ax.set_xlabel(
        f"Raw margin     ·     baseline {result.baseline:+.3f}     →     output {result.margin:+.3f}",
        fontsize=9,
        color=INK,
        labelpad=7,
    )
    return fig


def pdf_report(profile, result, reviews=None):
    fig = Figure(figsize=(8.27, 11.69))

    def line(y, text, x=0.075, size=10, color=INK, weight="normal", font="DejaVu Sans"):
        fig.text(x, y, text, fontsize=size, color=color, weight=weight, family=font)

    line(0.945, "BANK CHURN    /    RESEARCH PROTOTYPE", size=10, color=TEAL, weight="bold")
    line(0.897, f"Customer profile review    /    {result.model.label}", size=21, weight="bold")
    line(
        0.85,
        f"Raw score   {result.score:.4f}    /    {result.score:.2%}      Cutoff   {result.model.cutoff:.2f}      Band   {result.band}",
        size=12,
    )
    decision = "Flagged for review" if result.flagged else "Below cutoff"
    line(
        0.823,
        f"{decision}. Decisions use the raw score. The high band begins at {HIGH:.2f}.",
    )
    displayed = reviews.values() if reviews is not None else [result]
    rates = "      ".join(f"{r.model.label}  {r.estimate.probability:.2%}" for r in displayed)
    line(0.791, "Calibrated churn probability     " + rates, size=11, color=TEAL, weight="bold")
    line(
        0.769,
        "Estimates use historical exit rates for similar scores. No forecast period is specified.",
        size=9,
    )
    line(0.733, "Review prompts", size=13, weight="bold")
    y = 0.708
    for i, item in enumerate(result.suggestions, 1):
        line(
            y,
            f"{i}. {item['Recommendation_ID']}    /    {item['Trigger']}",
            weight="bold",
            color=TEAL,
        )
        line(y - 0.021, item["Recommendation"], size=9)
        y -= 0.044
    line(0.562, "Inputs and TreeSHAP contributions", size=13, weight="bold")
    line(
        0.534,
        "Geography and gender use indicators. A value of 1 means the category applies.",
        size=9,
    )
    line(0.499, "MODEL INPUT", size=9, weight="bold")
    line(0.499, "VALUE", x=0.55, size=9, weight="bold")
    line(0.499, "MARGIN CHANGE", x=0.73, size=9, weight="bold")
    for i, (name, value, delta) in enumerate(
        explanation(profile, result).itertuples(index=False, name=None)
    ):
        y = 0.473 - 0.024 * i
        line(y, name)
        line(
            y,
            f"{value:,.2f}" if name in ("Balance", "Estimated salary") else f"{value:.0f}",
            x=0.55,
        )
        line(y, f"{delta:+.4f}", x=0.73, color=TEAL if delta >= 0 else RUST)
    line(
        0.139,
        f"Baseline   {result.baseline:+.4f}       Total margin   {result.margin:+.4f}",
        weight="bold",
    )
    line(0.097, "Attributions describe the model. No retention effect was measured.", size=9)
    line(
        0.076,
        "Use fictional profiles only. Do not use these prompts for eligibility, pricing or automatic contact.",
        size=9,
    )
    out = BytesIO()
    fig.savefig(out, format="pdf", metadata={"Title": "Bank churn | Profile review"})
    return out.getvalue()
