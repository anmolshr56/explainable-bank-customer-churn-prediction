"""Deterministic prompts for human review. No treatment effects are estimated."""

import math

ACTION_TEXT = {
    "Engagement outreach": "Check for unresolved service issues or barriers to using the account.",
    "Product portfolio review": "Check whether the current products still meet the customer’s needs.",
    "Relationship-focused service": "Review service needs before discussing the account balance.",
    "Early relationship support": "Check for incomplete onboarding or unanswered questions.",
    "Priority retention review": "Ask a specialist to review the case before considering contact.",
    "Targeted retention review": "Review the account context before considering any action.",
    "Routine engagement monitoring": "Continue routine service. The score is below the review cutoff.",
}


def risk_band(score, decision_threshold=0.55, high_threshold=0.75):
    if not 0 <= score <= 1 or not 0 < decision_threshold < high_threshold <= 1:
        raise ValueError("Invalid score or band boundaries.")
    if score >= high_threshold:
        return "High"
    return "Medium" if score >= decision_threshold else "Below threshold"


def generate_recommendations(
    profile,
    shap_by_feature,
    prediction,
    score,
    threshold=0.55,
    high_threshold=0.75,
    *,
    top_k=3,
    min_share=0.10,
):
    """Rank all positive terms before filtering. Non-actionable features use slots too."""
    band = risk_band(score, threshold, high_threshold)
    if prediction not in (0, 1) or bool(prediction) != (score >= threshold):
        raise ValueError("Prediction and threshold disagree.")
    if top_k < 1 or not 0 <= min_share <= 1:
        raise ValueError("Invalid eligibility rule.")

    def item(action, trigger, priority=99, value=None, share=None):
        return {
            "Priority": priority,
            "Trigger": trigger,
            "Recommendation_ID": action,
            "Recommendation": ACTION_TEXT[action],
            "SHAP_Value_Raw_Margin": value,
            "Positive_Share": share,
        }

    if not prediction:
        return [item("Routine engagement monitoring", "Below decision threshold")], band
    positive = []
    for name, value in shap_by_feature.items():
        if not math.isfinite(value):
            raise ValueError("Expected finite contributions.")
        if value > 0:
            positive.append((name, value))
    positive.sort(key=lambda pair: pair[1], reverse=True)
    mass = sum(value for _, value in positive)
    rules = {
        "Is Active Member": (profile.get("IsActiveMember") == 0, "Engagement outreach"),
        "Number of Products": (profile.get("NumOfProducts", 0) >= 3, "Product portfolio review"),
        "Balance": (profile.get("Balance", 0) > 0, "Relationship-focused service"),
        "Tenure": (profile.get("Tenure", 99) <= 2, "Early relationship support"),
    }
    choices = []
    for name, value in positive[:top_k]:
        eligible, action = rules.get(name, (False, None))
        if eligible and value / mass >= min_share:
            choices.append(item(action, name, len(choices) + 1, value, value / mass))
    if not choices:
        fallback = "Priority retention review" if band == "High" else "Targeted retention review"
        choices.append(item(fallback, "Overall predicted risk"))
    return choices[:3], band
