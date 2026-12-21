"""Documentary scope only. Amendment dispositions belong to the signed reviewer."""
from contracts.tender_review import TenderActiveFindingV1


def _finding(record):
    return TenderActiveFindingV1(record_pin=record.pin(), opinion=record.user_note,
                                 exact_quote=record.exact_quote, action=record.action)


def _coverage(document, items, records):
    # A cell and its selectable paragraphs share a block id, but only the
    # whole-cell occurrence can establish coverage of the entire block.
    by_block = {}
    for item in items:
        subject = item["subject"]
        by_block.setdefault(subject["source_block_ref"], []).append(subject)
    states = {}
    full_text = {block.block_id: block.content for block in document.blocks}
    for record in records:
        subject = record.subject
        block = subject.source_block_ref
        if subject.model_dump(mode="json") not in by_block.get(block, ()):
            raise ValueError("REPORT_POSITION_MISMATCH")
        if record.status != "RECORDED":
            continue
        if record.action in ("REQUEST_MATERIAL", "LEAVE_UNRESOLVED"):
            states[block] = "UNRESOLVED"
        elif record.exact_quote != full_text[block]:
            states.setdefault(block, "PARTIAL")
        elif states.get(block) != "UNRESOLVED":
            states[block] = "RECORDED"
    result = []
    for block in document.blocks:
        if block.block_type not in ("paragraph", "cell") or not isinstance(block.content, str) or not block.content.strip():
            continue
        state = states.get(block.block_id, "UNREVIEWED" if block.block_id in by_block else "EXCLUDED")
        if state == "PARTIAL":
            state = "UNRESOLVED"
        result.append(dict(source_block_ref=block.block_id, block_type=block.block_type, ordinal=block.ordinal, state=state))
    return result


def documentary_snapshot(service, ctx, command, target, records):
    _, preparation, identity, document, _ = target
    items = service._items(identity, document, preparation)
    snapshot = dict(document_coverage=_coverage(document, items, records))
    amendment = command.external_amendment
    if amendment is None:
        return snapshot, ()
    prior = service.get_report(ctx=ctx, pin=amendment.predecessor_report_pin)
    if (prior.schema_version != "tender_review_report.v1" or prior.episode_pin or prior.document_decision
            or prior.admitted_advisory or prior.target_artifact_pin == command.target_artifact_pin
            or prior.source_hash == identity.source_hash):
        raise ValueError("AMENDMENT_DISTINCT_DOCUMENTARY_TARGET_REQUIRED")
    service.report_source(ctx=ctx, pin=prior.pin())
    previous = prior.active_findings or tuple(_finding(r) for r in prior.records if r.status == "RECORDED")
    old = {f.record_pin: f for f in previous}
    current = {r.pin(): r for r in records if r.status == "RECORDED"}
    if set(old) != {f.previous_record_pin for f in amendment.findings}:
        raise ValueError("AMENDMENT_INCOMPLETE_PREDECESSOR")
    active = []
    for decision in amendment.findings:
        evidence = current.get(decision.evidence_record_pin)
        if evidence is None:
            raise ValueError("AMENDMENT_CURRENT_EVIDENCE_REQUIRED")
        if decision.disposition == "RETAINED":
            if evidence.action in ("REQUEST_MATERIAL", "LEAVE_UNRESOLVED"):
                raise ValueError("AMENDMENT_UNRESOLVED_RETENTION")
            active.append(old[decision.previous_record_pin])
        else:
            active.append(_finding(evidence))
    linked = {link.evidence_record_pin for link in amendment.findings}
    active.extend(_finding(r) for pin, r in current.items() if pin not in linked)
    snapshot.update(external_amendment=amendment.model_dump(mode="json"),
                    active_findings=[f.model_dump(mode="json") for f in active])
    # Re-read original identities under this actor, including prior retained corrections.
    verify_pins = dict.fromkeys((*old, *prior.review_record_pins))
    return snapshot, tuple(service.get_record(ctx=ctx, pin=pin) for pin in verify_pins)
