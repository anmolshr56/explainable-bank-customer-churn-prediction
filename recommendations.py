"""Transparent heuristic churn-retention recommendation rules.

SHAP values are model raw-margin contributions, not causal effects. The 10%
positive-contribution-mass rule and top-three limit are design heuristics, not
empirically optimized or human-validated constants. These recommendations do
not establish that suggested actions reduce churn.
"""
from __future__ import annotations
from typing import Any

ACTION_TEXT = {
    "Engagement outreach": (
        "Engagement outreach: contact the customer and encourage active usage "
        "through relevant service support, engagement offers, or product assistance."
    ),
    "Product portfolio review": (
        "Product portfolio review: review the customer's existing products, "
        "clarify their benefits, and check whether the portfolio matches their needs."
    ),
    "Relationship-focused service": (
        "Relationship-focused service: provide proactive customer support and "
        "review whether the customer's current financial service needs are addressed."
    ),
    "Early relationship support": (
        "Early relationship support: strengthen engagement through onboarding "
        "assistance, service guidance, and regular relationship touchpoints."
    ),
    "Priority retention review": (
        "Priority retention review: conduct proactive customer outreach, review "
        "service satisfaction, and identify suitable retention options."
    ),
    "Targeted retention review": (
        "Targeted retention review: assess customer needs, service satisfaction, "
        "and available retention options."
    ),
    "Routine engagement monitoring": (
        "Routine engagement monitoring: maintain service quality and monitor "
        "future changes in customer behaviour."
    ),
}


def risk_band(score: float, decision_threshold: float = 0.55,
              high_threshold: float = 0.75) -> str:
    """Display band only; 0.75 is a heuristic, not an independently tuned cutoff."""
    if score >= high_threshold:
        return "High"
    if score >= decision_threshold:
        return "Medium"
    return "Below threshold"


def generate_recommendations(profile: dict[str, Any],
                             shap_by_feature: dict[str, float],
                             prediction: int, score: float,
                             threshold: float = 0.55,
                             high_threshold: float = 0.75
                             ) -> tuple[list[dict[str, Any]], str]:
    """Generate ranked heuristic actions from positive SHAP drivers.

    Action-specific rules need a positive contribution in the top three positive
    SHAP features and at least 10% of all positive-contribution mass. Actions
    are sorted by contribution size. These thresholds are transparent heuristics.
    """
    band = risk_band(float(score), threshold, high_threshold)
    if int(prediction) != 1 or float(score) < float(threshold):
        return ([{
            "Priority": 99,
            "Trigger": "Below decision threshold",
            "Recommendation_ID": "Routine engagement monitoring",
            "Recommendation": ACTION_TEXT["Routine engagement monitoring"],
            "SHAP_Value_Raw_Margin": float("nan"),
        }], band)

    positive = []
    for feature, value in shap_by_feature.items():
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if value > 0 and value == value and abs(value) != float("inf"):
            positive.append((str(feature), value))
    positive.sort(key=lambda item: item[1], reverse=True)
    total_positive = sum(value for _, value in positive)
    supported_features = {
        name for name, value in positive[:3]
        if total_positive > 0 and value / total_positive >= 0.10
    }

    candidates: list[dict[str, Any]] = []
    def add(feature: str, condition: bool, recommendation_id: str) -> None:
        value = float(shap_by_feature.get(feature, 0.0))
        if condition and feature in supported_features and value > 0:
            candidates.append({
                "Priority": 0,
                "Trigger": feature,
                "Recommendation_ID": recommendation_id,
                "Recommendation": ACTION_TEXT[recommendation_id],
                "SHAP_Value_Raw_Margin": value,
            })

    add("Is Active Member", int(profile.get("IsActiveMember", 1)) == 0,
        "Engagement outreach")
    add("Number of Products", int(profile.get("NumOfProducts", 0)) >= 3,
        "Product portfolio review")
    # Suppress balance-specific language when a zero balance has no holding context.
    add("Balance", float(profile.get("Balance", 0.0)) > 0,
        "Relationship-focused service")
    add("Tenure", float(profile.get("Tenure", 99.0)) <= 2,
        "Early relationship support")

    candidates.sort(key=lambda item: item["SHAP_Value_Raw_Margin"], reverse=True)
    candidates = candidates[:3]
    for rank, candidate in enumerate(candidates, start=1):
        candidate["Priority"] = rank
    if not candidates:
        fallback = "Priority retention review" if band == "High" else "Targeted retention review"
        candidates = [{
            "Priority": 99,
            "Trigger": "Overall predicted risk",
            "Recommendation_ID": fallback,
            "Recommendation": ACTION_TEXT[fallback],
            "SHAP_Value_Raw_Margin": float("nan"),
        }]
    return candidates, band
