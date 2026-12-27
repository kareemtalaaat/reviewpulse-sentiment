"""Scan every committed text artefact for e-mail addresses and phone numbers.

The brief says any e-mail address or phone number found in a review must be
redacted before the text is shared anywhere.  This script is the evidence that
nothing slipped through into the files that leave the machine.

Output: outputs/pii_scan.json
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?<![0-9A-Za-z])\+?\d{2,4}(?:[ -]\d{2,4}){2,}(?![0-9A-Za-z])")

SCAN = [
    ROOT / "error_analysis.csv",
    ROOT / "outputs" / "results_table_val.csv",
    ROOT / "outputs" / "results_table_test.csv",
    ROOT / "outputs" / "classification_report_transformer_val.txt",
    ROOT / "outputs" / "classification_report_transformer_test.txt",
    ROOT / "outputs" / "improvement_val.csv",
    ROOT / "outputs" / "baseline_cv.csv",
    ROOT / "outputs" / "split_summary.csv",
    ROOT / "data" / "splits" / "train.csv",
    ROOT / "data" / "splits" / "val.csv",
    ROOT / "data" / "splits" / "test.csv",
]
SCAN += sorted((ROOT / "outputs").glob("predictions_*.csv"))


def main() -> None:
    findings = []
    for path in SCAN:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8-sig", errors="ignore")
        emails = [m for m in EMAIL_RE.findall(text) if not m.endswith("@example.com")]
        phones = PHONE_RE.findall(text)
        findings.append({
            "file": str(path.relative_to(ROOT)),
            "email_matches": len(emails),
            "phone_matches": len(phones),
        })
    clean = all(f["email_matches"] == 0 and f["phone_matches"] == 0 for f in findings)
    result = {"files_scanned": len(findings), "clean": clean, "findings": findings}
    (OUTPUTS / "pii_scan.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    assert clean, "personal data found in a committed file"


if __name__ == "__main__":
    main()
