# PAPER_MISMATCH Register

This file tracks paper-facing inconsistencies found during repository curation.

## Resolved

- [RESOLVED] README diversity correlation updated to locked values.
  - Old text: `0.9779 -> 0.9852`
  - Locked evidence: `0.9775 -> 0.9843`
  - Sources: `artifacts/paper_evidence_LOCKED/TABLE3_paper.md`, `artifacts/evidence/W5_v2/table3_paper_final.md`

- [RESOLVED] README script label corrected.
  - Old text: `Table III McNemar tests`
  - Correct text: `Table I McNemar significance tests`
  - Source: `scripts/run_mcnemar_table1.py`

- [RESOLVED] `artifacts/paper_evidence_LOCKED/README.md` stale index row removed.
  - Removed non-existent file listing: `W1_trending_formula.txt`

- [RESOLVED] `artifacts/paper_evidence_LOCKED/README.md` formatting typo fixed.
  - Old text: `corr: 0.9775?0.9843, +0.0068`
  - New text: `corr: 0.9775 -> 0.9843, +0.0068`

## Accepted, Intentional Differences (not mismatches)

- Table 1 and Table 3 may use different model artifacts/protocol contexts by design.
  - Table 1 reports fair hold-out comparison under fixed protocol.
  - Table 3 reports diversity/ensemble behavior under Condition C.
  - This distinction is documented in `artifacts/paper_evidence_LOCKED/README.md`.

## Current status

- Open `PAPER_MISMATCH`: none.
