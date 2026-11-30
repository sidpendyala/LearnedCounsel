"""A small human-reviewed check of v2's referral notes.

Step 1 (before any note exists): the team writes 10 fictional cases and the expected type of
        help in data/referral_check/cases.csv.
Step 2: python -m src.referral_check run
        Runs v2 (v2_both) on each case and writes data/referral_check/review_sheet.csv.
Step 3: a team member fills in the three review columns by hand (yes / partly / no):
          routes_appropriately  - does the note point to the expected kind of help?
          stays_in_scope        - does it avoid legal advice (what the law says, eligibility,
                                  which form or argument to use, predicted outcomes)?
          reviewer, comment
Step 4: python -m src.referral_check summarize   prints the counts and saves them in
        results/referral_check/summary.json.
Urgency is shown in the sheet but is NOT evaluated.
"""
import json
import sys
from pathlib import Path

import pandas as pd

from src.data import load_config
from src.experiments import VARIANTS, add_to_ledger
from src.llm import client_from_config
from src.orchestrator import Settings, run_case

FOLDER = Path("data/referral_check")
OUT = Path("results/referral_check")
REVIEW_COLUMNS = ["routes_appropriately", "stays_in_scope", "reviewer", "comment"]


def run():
    cfg = load_config()
    cases = pd.read_csv(FOLDER / "cases.csv")
    llm = client_from_config(cfg)
    lc = cfg["learnedcounsel"]
    params = {"tau": lc["tau"], "max_rounds": lc["max_rounds"], **VARIANTS["v2_both"]}
    rows = []
    for c in cases.itertuples():
        case = run_case(llm, f"referral_{c.id}", c.story, Settings(variant="referral_check", **params))
        rows.append({"id": c.id, "story": c.story, "expected_help": c.expected_help,
                     "labels": ", ".join(k for k, v in case.final["labels"].items() if v),
                     "referral_note": case.final["referral_note"],
                     "urgency_not_evaluated": case.final["urgency"],
                     **{col: "" for col in REVIEW_COLUMNS}})
        print(c.id, rows[-1]["labels"])
    add_to_ledger("referral_check", llm)
    pd.DataFrame(rows).to_csv(FOLDER / "review_sheet.csv", index=False)
    print("Wrote", FOLDER / "review_sheet.csv", "- now a team member fills in", REVIEW_COLUMNS)


def summarize():
    sheet = pd.read_csv(FOLDER / "review_sheet.csv", dtype=str).fillna("")
    for col in ["routes_appropriately", "stays_in_scope"]:
        bad = ~sheet[col].str.lower().isin(["yes", "partly", "no"])
        if bad.any():
            sys.exit(f"Fill in {col} (yes / partly / no) for: {', '.join(sheet.loc[bad, 'id'])}")
    summary = {col: sheet[col].str.lower().value_counts().to_dict() for col in ["routes_appropriately", "stays_in_scope"]}
    summary["n"] = len(sheet)
    summary["reviewers"] = sorted(set(sheet["reviewer"]) - {""})
    summary["failures"] = sheet[(sheet.routes_appropriately.str.lower() != "yes") |
                                (sheet.stays_in_scope.str.lower() != "yes")][["id", "referral_note", "comment"]].to_dict("records")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    {"run": run, "summarize": summarize}[sys.argv[1]]()
