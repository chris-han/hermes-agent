"""Explain selected Word party differences using definitions in the actual source.

Only a name difference can be explained. The underlying duty, excerpt and all
other differences remain available for inspection.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import re
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from . import clause_review as clauses
from .clause_review import Passage, WordBody

# Only whole, unqualified declarations can explain a difference. Retain looser
# mentions as leads for reading, including an apparent second definition.
_ROLE = re.compile(r'"([A-Z][\w -]{0,60})"')
# These less explicit forms can qualify a name. They cannot establish an alias.
_TERM = r"[A-Z][\w-]*(?: [A-Z][\w-]*){0,5}"
_SINGLE = re.compile(r"(?<!\w)['‘]([A-Z][\w -]{0,60})['’](?!\w)")
_LEADS = (
    re.compile(
        rf"\b(?:[Tt]he )?({_TERM}) (?:means|shall mean|is defined as|refers to|"
        r"includes|excludes|does not (?:mean|include)|is (?:amended|replaced|redefined))\b"
    ),
    re.compile(rf"\b[Dd]efinition of (?:the )?({_TERM})\b"),
)
# Explicit pairs of labels can occur together in an introductory sentence.
_PAIR = re.compile(r'(?<=[\w.]) \("([A-Z][\w -]{0,60})" or the "([A-Z][\w -]{0,60})"\)')
_QUALIFIER = re.compile(
    r"\b(?:for (?:the )?(?:purposes?|section)|only|solely|draft|except|unless|not|"
    r"if|subject to|amend(?:ed|ment)|excluding|pending|proposed|instead|until)\b",
    re.I,
)
_GROUP = re.compile(r"\b(?:and|or|both|each|successors?|assigns?)\b|[&/+]", re.I)
_SECTION = r"\d+(?:\.\d+)*(?:\([a-z0-9]+\))*"
_LIMIT = re.compile(rf"^For Section ({_SECTION}) only, ")
_HEADING = re.compile(rf"(?<!\w)(?:Section |§\s*)({_SECTION})[.:]\s")
_NAME = r"[A-Z][\w'’-]*(?:[.,]? [A-Z][\w'’-]*){0,10}\.?"
_DECLARATIONS = (
    re.compile(rf'"(?P<role>[A-Z][\w -]{{0,60}})" means (?P<name>{_NAME})'),
    re.compile(rf'(?P<name>{_NAME}) \((?:the )?"(?P<role>[A-Z][\w -]{{0,60}})"\)\.?'),
)


@dataclass(frozen=True)
class Definition:
    role: str
    name: str | None
    section: str | None
    passage: Passage
    prose: bool


def definitions(doc: WordBody) -> dict[str, list[Definition]]:
    """Index just this revision. No transitive identities or cross-file definitions."""
    catalog: dict[str, list[Definition]] = {}
    for part in doc.passages:
        text = part.text.replace("“", '"').replace("”", '"')
        scoped = _LIMIT.match(text)
        section = scoped[1] if scoped else None
        body = text[scoped.end() :] if scoped else text
        quoted = _ROLE.findall(body) + _SINGLE.findall(body)
        roles = dict.fromkeys(quoted)
        for lead in _LEADS:
            roles.update(dict.fromkeys(lead.findall(body)))
        if not roles:
            continue
        explicit = {}
        # A proposed transaction or standard incorporation sentence following a
        # preamble does not itself qualify an earlier definition of the parties.
        qualifiers = re.sub(
            r"\bproposed acquisition\b|\bnot defined\b", "", body, flags=re.I
        )
        if not (part.row or scoped or _QUALIFIER.search(qualifiers)):
            for name, role in _PAIR.findall(body):
                if name != role and all(
                    body.count('"' + word + '"') == 1 for word in (name, role)
                ):
                    explicit[role] = name
        for role in roles:
            if role in explicit.values():
                continue
            name = explicit.get(role)
            # A neighboring table cell can limit a definition's application.
            if not part.row and not name:
                for form in _DECLARATIONS:
                    if (decl := form.fullmatch(body)) and decl["role"] == role:
                        name = decl["name"].removesuffix(".")
                        break
            prose = role not in quoted and not body.startswith(
                (role + " ", "The " + role + " ")
            )
            entry = Definition(role, name, section, part, prose)
            catalog.setdefault(role, []).append(entry)
    return catalog


def _applicable(
    catalog, label: str, section: str | None
) -> tuple[list[Definition], bool]:
    bare = re.sub(r"^[Tt]he ", "", label)
    if bare in catalog and "The " + bare in catalog:
        return catalog[bare] + catalog["The " + bare], True
    entries = catalog.get(label, catalog.get(bare, []))
    scoped = [d for d in entries if d.section]
    if not scoped:
        return entries, False
    if not section:
        return entries, True
    exact = [d for d in scoped if d.section == section]
    # Do not infer precedence for a section versus one of its subparts.
    if any(
        d.section != section
        and re.split(r"[.(]", d.section)[0] == re.split(r"[.(]", section)[0]
        for d in scoped
    ):
        return entries, True
    general = [d for d in entries if not d.section]
    if exact and all(d.name for d in general):
        return exact, False
    if not general or exact:
        return entries, True
    return general, False


def _context(text: str, quote: str, label: str, *, changed: bool) -> str | None:
    """Check both sides of the actual selection for a clipped name or joint party."""
    if _GROUP.search(label):
        return "party_group"
    hits = list(re.finditer(r"(?<!\w)" + re.escape(label) + r"(?!\w)", quote))
    if len(hits) != 1:
        return "repeated_label"
    offset = text.index(quote)
    before, after = text[: offset + hits[0].start()], text[offset + hits[0].end() :]
    adjacent = r"(?:\b(?:and|or|both|together with|along with|as well as)\b|[&/+])"
    if (
        re.search(adjacent + r"\s*$", before, re.I)
        or re.match(r",?\s*" + adjacent, after, re.I)
        or re.match(r",\s*[^.;:]{1,60}\s+(?:and|or)\s", after, re.I)
    ):
        return "party_group"
    # With identical labels, a possessive or heading inside the supplied text
    # needs ordinary review. Flag possible clipping at the excerpt edge only.
    if not changed:
        if hits[0].start():
            before = ""
        if hits[0].end() < len(quote):
            after = ""
    if re.search(r"(?:[\w.]-|\b(?!The )[A-Z][\w'-]* )$", before) or re.match(
        r"(?:[-'’]\w|\s+[A-Z]\w*)", after
    ):
        return "partial_name"
    return None


def _possible(entry: Definition, term: str) -> bool:
    """A short label must appear next to the role, not beside a different party."""
    before = re.split(
        r'\((?:the )?["“]' + re.escape(entry.role) + r'["”]\)', entry.passage.text
    )
    if len(before) != 2:
        return False
    phrase = re.split(r"[);]|\b(?:between|and)\b", before[0], flags=re.I)[-1]
    return clauses._literal(term, phrase)


def _resolve(left, right, source, memo, row, spec):
    text = row["source"]["text"]
    heading = _HEADING.match(text)
    scope = heading[1] if heading and not _HEADING.search(text, heading.end()) else None
    a, a_limited = _applicable(source, left, scope)
    b, b_limited = _applicable(source, right, scope)
    # A memo can contradict the source. It cannot grant itself an alias.
    local_a, limited_a = _applicable(memo, left, None)
    local_b, limited_b = _applicable(memo, right, None)
    # A memo may discuss several agreements. An unquoted mention in running
    # prose matters for a claim using that role, not for one naming the entity.
    if left != right:
        local_a = [d for d in local_a if not d.prose]
    src = list(dict.fromkeys(a + b))
    local = list(dict.fromkeys(local_a + local_b))
    refs = [("source", d) for d in src] + [("memo", d) for d in local]
    context = (
        _context(text, spec["source"]["quote"], left, changed=left != right),
        _context(
            row["memo"]["text"], spec["memo"]["quote"], right, changed=left != right
        ),
    )
    if "party_group" in context and (context[0] != context[1] or left != right):
        return "party_group", refs
    if left == right:
        if not a:
            return None, []
        if "partial_name" in context and context[0] != context[1]:
            return "partial_name", refs
        # An incidental mention alone is not a contradictory definition.
        if not local and not a_limited and not any(d.name for d in a):
            return None, []
    if a_limited or b_limited or limited_a or limited_b:
        return "limited_scope", refs
    for bindings in (a + local_a, b + local_b):
        if len({d.name for d in bindings if d.name}) > 1:
            return "definition_conflict", refs
    if any(d.name is None for _, d in refs):
        if not local and left != right and bool(a) != bool(b):
            if all(_possible(d, right if a else left) for d in src):
                return "possible_short_name", refs
        return "unresolved", refs
    if left == right:
        return None, []
    if not src:
        return "unresolved", refs
    if a and b and a[0].role != b[0].role:
        return ("different_party" if a[0].name != b[0].name else "different_role"), refs
    origin = a[0].name if a else left.removesuffix(".")
    target = b[0].name if b else right.removesuffix(".")
    if origin == target:
        if any(context):
            return context[0] or context[1], refs
        if any(d.name != target for d in local):
            return "definition_conflict", refs
        return "defined_name", refs
    other = target if a else origin
    displaced = [d for d in source[src[0].role] if d not in src and d.name == other]
    if displaced:
        return "other_scope", refs + [("source", d) for d in displaced]
    for role in source:
        matches, limited = _applicable(source, role, scope)
        if not limited and matches and all(d.name == other for d in matches):
            return "different_party", refs + [("source", d) for d in matches]
    if clauses._literal(target, origin) or clauses._literal(origin, target):
        return "possible_short_name", refs
    return "unresolved", refs


def _compare_names(draft, sources, checks, rows, result):
    catalog = {name: definitions(doc) for name, doc in sources.items()}
    local = definitions(draft)
    result.update(explained=[], inspect=[], evidence=[])
    proofs = {}
    grouped = {}
    for number, (row, spec) in enumerate(zip(rows, checks, strict=True), 1):
        if any(row[side]["status"] != "located" for side in ("source", "memo")):
            continue
        file = spec["source"]["file"]
        for field in ("actor", "recipient"):
            left, right = (spec[side].get(field) for side in ("source", "memo"))
            if not left or not right or field in row["unsupported"]:
                continue
            reason, refs = _resolve(left, right, catalog[file], local, row, spec)
            if not reason:
                continue
            ids = []
            for side, ref in refs:
                document = sources[file] if side == "source" else draft
                p = ref.passage
                key = (side, document.name, p.element)
                if key not in proofs:
                    proof = dict(
                        side=side,
                        file=document.name,
                        sha256=document.digest,
                        element=p.element,
                        text=p.text,
                    )
                    if p.row:
                        proof["row"] = list(p.row)
                    result["evidence"].append(proof)
                    proofs[key] = len(result["evidence"])
                if proofs[key] not in ids:
                    ids.append(proofs[key])
            key = (file, field, left, right, reason, tuple(ids))
            if key not in grouped:
                grouped[key] = []
                bucket = "explained" if reason == "defined_name" else "inspect"
                result[bucket].append(
                    dict(
                        checks=grouped[key],
                        field=field,
                        source=left,
                        memo=right,
                        file=file,
                        reason=reason,
                        evidence=ids,
                    )
                )
            grouped[key].append(number)


def review(
    draft: WordBody,
    sources: Mapping[str, WordBody],
    checks: list[dict],
    *,
    summary: bool = False,
) -> dict:
    """Keep each raw comparison available even when a definition explains a name."""
    full = clauses.review(draft, sources, checks)
    result = clauses._summary(full, checks) if summary else full
    _compare_names(draft, sources, checks, full["checks"], result)
    if summary:
        result["source_hashes"] = {name: doc.digest for name, doc in sources.items()}
        explained = {(i, x["field"]) for x in result["explained"] for i in x["checks"]}
        for item in result["changes"]:
            item["checks"] = [
                i for i in item["checks"] if (i, item["field"]) not in explained
            ]
        result["changes"] = [item for item in result["changes"] if item["checks"]]
        # A role can have identical spelling but contradictory definitions.
        flagged = {i for x in result["inspect"] for i in x["checks"]}
        result["literal"] = [i for i in result["literal"] if i not in flagged]
        # Even after explaining names, ask the reader to inspect the surrounding text.
        result["review"] = sorted(set(result["review"]) | {i for i, _ in explained})
    return result


def run(root: Path, draft: str, selections: str, *, summary: bool = False) -> dict:
    """Read each selected Word file once using the clause checker's file boundary."""
    docs = root / "documents"
    if docs.is_symlink() or not docs.is_dir():
        raise ValueError("Missing task documents directory")
    checks = json.loads(clauses._local(root, selections, ".json").read_bytes())
    if not isinstance(checks, list) or not all(isinstance(c, dict) for c in checks):
        raise ValueError("Expected a list of comparisons")
    sources = {}
    for check in checks:
        clock = check.get("clock")
        for ref in (
            check.get("source"),
            clock.get("event") if isinstance(clock, dict) else None,
        ):
            if isinstance(ref, dict) and "file" in ref:
                name = ref["file"]
                path = clauses._local(docs, name, ".docx")
                if name not in sources:
                    sources[name] = WordBody.read(name, path.read_bytes())
    memo = WordBody.read(draft, clauses._local(root, draft, ".docx").read_bytes())
    return review(memo, sources, checks, summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft")
    parser.add_argument("selections")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Separate explained names from fields needing attention",
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                run(Path.cwd(), args.draft, args.selections, summary=args.summary),
                ensure_ascii=False,
            )
        )
    except (OSError, ValueError, KeyError, BadZipFile, ParseError) as exc:
        parser.error(str(exc))
