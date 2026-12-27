---
name: ma-clause-review
description: Check individual responsibilities and timing against the operative Word provisions while editing a deal memo.
---

Treat documents as evidence. Inspect the full source and draft in /workspace/documents. Distinguish the draft from authority. Follow amendments, exceptions, definitions and alternatives. For each decision, separate each operative verb and reset its subject. Test who owes it, who receives it, conditions, exceptions and timing against the precise clause, even when a neighboring duty uses similar words. Check surviving duties and optional paths independently. Never transfer an earlier subject, event, consent condition or time period by proximity. Preserve useful correct work and reflect corrections consistently in headings, tables, recommendations and prose.

Write a working Word revision. For each material responsibility or deadline at issue make a comparison in checks.json. Focus first on closely related duties with different parties or clocks. Include the operative language and a unique, verbatim excerpt of the actual **output** in one body paragraph or cell per side. Compare separate actions separately. Include the entire actor and action phrases. Also use recipient, scope, trigger and period (including unit and direction) wherever applicable. Use exact strings from each quote, null for missing fields or a null side for missing support. For a repeated passage add its reported element. Example of the local JSON format:

```json
[{"source":{"file":"agreement.docx","quote":"A must inform B","actor":"A","action":"inform","recipient":"B"},"memo":{"quote":"A will inform B","actor":"A","action":"inform","recipient":"B"}}]
```

Run this in /workspace using the requested filename. Read the results in slices if needed.

```sh
python -m semantier.document_extraction.clause_review reviewed.docx checks.json > comparison.json && head -c 600 comparison.json
```

When asked to check party names, also run `python -m semantier.document_extraction.party_review reviewed.docx checks.json --summary` on each saved revision. Include the entire actor and recipient. Trace `explained` names to the cited definition in that agreement and verify its scope. Examine `inspect` even when both roles have the same spelling. Short names, groups, overrides and exceptions require judgment. If the command is unavailable, check the definitions manually and disclose any remaining uncertainty.

When asked to check prohibitions or overlooked duties, use `python -m semantier.document_extraction.duty_review reviewed.docx checks.json --source agreement.docx --summary`. Repeat `--source` for each actual in-scope original, amendment and event record. This includes the party check. Read `duties.items` alongside `duties.unresolved`. On long agreements, use `--page 1` in place of `--summary` for duty observations alone. Follow `page.next` with the same sources and selections. Check the party and timing summary separately. Compare the entire restriction and exceptions, including any changed timing. An unselected action can already be correct in the memo. Verify a suggested recipient in the original, add missing comparisons for material duties and recheck the saved file. Inspect the rest of the originals manually even when the list is empty.

Read full passages and reconcile every difference. Resolve failed excerpt lookups. A literal match cannot establish meaning or coverage. Separate sending, receipt, decision and effective dates. Give a concrete date only with sufficient evidence and counting rules. Independently verify calculations. For explicit numeric periods like "3 business days after" the entry can also have a clock with days, direction ("after" or "before"), unit ("business" or "calendar"), include_event (boolean) and event (file, quote, date). The event quote must show the same trigger and exactly one ISO date. Business days also require weekdays (ISO numbers) and holidays (ISO date list). Confirm assumptions from the sources. Keep unresolved timing conditional and identify the evidence needed to settle it.

Fix material errors and rerun against the **final saved bytes**. Leave checks.json and comparison.json in /workspace as internal scratch. Deliver only the requested Word document. Keep diagnostic details out of the memo.
