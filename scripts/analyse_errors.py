import json
from collections import Counter
from pathlib import Path

import pandas as pd


FIXES = {
    "mixed_sentiment": "Test contrast-aware features around but and لكن.",
    "negation": "Test marking words near English and Arabic negators.",
    "narrative_or_quote": "Distinguish quoted or story content from the reviewer's judgment.",
    "short_context": "Test character features and collect more short reviews.",
    "implicit_complaint": "Test features for consequences and repair language.",
}


def main():
    candidates = pd.read_csv("reports/validation_candidates.csv")
    tags = json.loads(Path("scripts/validation_tags.json").read_text(encoding="utf-8"))
    annotations = pd.DataFrame(tags).rename(columns={"id": "validation_id", "type": "error_type"})
    if annotations["validation_id"].duplicated().any():
        raise ValueError("Duplicate annotation IDs")
    rows = annotations.merge(candidates, on="validation_id", validate="one_to_one")
    if len(rows) != len(annotations):
        raise ValueError("An annotation does not match a validation error")
    if not all(q in str(t) for q, t in zip(rows["quote"], rows["text"])):
        raise ValueError("An evidence quote does not match its review")
    rows["proposed_fix"] = rows["error_type"].map(FIXES)
    if rows["proposed_fix"].isna().any():
        raise ValueError("Unknown error type")
    rows = rows.sort_values(["confidence", "validation_id"], ascending=[False, True])
    columns = ["validation_id", "language", "true_label", "predicted_label", "confidence",
               "error_type", "quote", "note", "proposed_fix"]
    rows[columns].to_csv("reports/error_analysis.csv", index=False, encoding="utf-8-sig")
    rows[columns].to_csv("error_analysis.csv", index=False, encoding="utf-8-sig")
    counts = Counter(rows["error_type"])
    languages = rows["language"].value_counts().to_dict()
    lines = ["# Validation error analysis", "",
             f"Hand-tagged {len(rows)} validation mistakes, including {languages.get('ar', 0)} Arabic "
             f"and {languages.get('en', 0)} English. The sample was selected by confidence within "
             "each language. It is not a random sample of all errors.",
             "", "The model was fitted on training rows only. Confidence is the probability "
             "assigned to the predicted class. Tags are manual interpretations and may overlap "
             "in meaning. Each row has one primary tag.",
             "", "## Primary tags", "", "| Type | Count | Proposed fix |", "| --- | --- | --- |"]
    for kind, count in counts.most_common():
        lines.append(f"| {kind} | {count} | {FIXES[kind]} |")
    lines += ["", "## Examples", ""]
    for kind in counts:
        for _, row in rows[rows["error_type"] == kind].head(2).iterrows():
            lines.append(f"- {row['language']}, {row['true_label']} → {row['predicted_label']} "
                         f"({row['confidence']:.3f}): “{row['quote']}” {row['note']}")
    lines += ["", "## Experiment", "",
              "The negation-marking experiment and its validation results are in "
              "`reports/negation_experiment.md`. The validation set informed the proposal, "
              "so the result is exploratory. The test set is not used for this experiment.", ""]
    Path("reports/error_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(rows)} tagged errors: {languages}")


if __name__ == "__main__":
    main()
