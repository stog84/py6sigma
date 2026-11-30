"""Formatting helpers for hypothesis-test conclusions."""


def conclusion_heading(confidence_level: float, *, plural: bool = False) -> str:
    label = "Conclusions" if plural else "Conclusion"
    percentage = 100 * confidence_level
    displayed = f"{percentage:.12g}"
    if displayed == "100" and confidence_level < 1:
        displayed = str(percentage)
    return f"{label} (with {displayed}% confidence)"


def conclusion(p_value: float | None, alpha: float, claim: str) -> str:
    if p_value is None:
        return "Conclusion unavailable because the p-value is unavailable."
    evidence = "sufficient" if p_value <= alpha else "insufficient"
    return f"There is {evidence} evidence to conclude that {claim}."
