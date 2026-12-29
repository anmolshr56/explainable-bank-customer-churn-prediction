"""Create a blank review sheet. Keep the generated rows off the public repository."""

import argparse

import pandas as pd
from audit import source
from engine import MODELS, ROOT, review


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="original")
    key = parser.parse_args().model
    _, frame, _, _ = source()
    rows = []
    for i, (profile, result) in enumerate(
        zip(frame.to_dict("records"), review(frame, key), strict=True), 1
    ):
        positive = sorted(
            ((name, v) for name, v in result.contributions.items() if v > 0),
            key=lambda pair: pair[1],
            reverse=True,
        )
        rows.append(
            dict(
                case_id=f"R{i:04d}",
                model=key,
                cutoff=result.model.cutoff,
                band=result.band,
                score=result.score,
                calibrated_probability=result.estimate.probability,
                **profile,
                drivers=" / ".join(f"{name} {v:+.4f}" for name, v in positive[:3]),
                prompts=" / ".join(a["Recommendation_ID"] for a in result.suggestions),
                triggers=" / ".join(a["Trigger"] for a in result.suggestions),
            )
        )
    output = ROOT / "results"
    if key != "original":
        output = output / key
    output.mkdir(parents=True, exist_ok=True)
    path = output / "review_template.csv"
    if path.exists():
        raise FileExistsError("Move the previous review sheet before generating another one.")
    full = pd.DataFrame(rows)
    full.to_csv(output / "case_audit.csv", index=False)
    sample = full.groupby("band").sample(n=20, random_state=42).sample(frac=1, random_state=42)
    for r in [1, 2]:
        for item in (
            "relevance_1_to_5",
            "consistency_1_to_5",
            "actionability_1_to_5",
            "clarity_1_to_5",
            "unsupported_yes_no",
            "notes",
        ):
            sample[f"reviewer_{r}_{item}"] = ""
    sample.to_csv(path, index=False)
    print("Created 60 unrated examples in", path)


if __name__ == "__main__":
    main()
