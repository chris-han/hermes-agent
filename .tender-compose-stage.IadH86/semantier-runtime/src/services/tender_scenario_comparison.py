"""Finite comparison of exact, replayed Tender counterfactuals."""

from eos.artifact_hashing import content_hash


def compare_tender_scenarios(command, previews):
    """Called after the Tender preview owner reopens and replays every input."""
    baseline = previews[0]
    snapshot = baseline.weighted_scenario
    if snapshot is None:
        raise ValueError("TENDER_COMPARISON_WEIGHTED_SCENARIO_REQUIRED")
    selection = snapshot.selection
    edited_facts = {selection.price_fact_ref, selection.second_fact_ref}

    def comparison_basis(preview):
        return (
            preview.organization_id, preview.workspace_id, preview.session_ref,
            preview.target_artifact_pin, preview.preparation_pin, preview.canonical_source_ir_pin,
            preview.subject, preview.target_evidence_refs, preview.model_binding,
            preview.execution_epoch.effective_policy_hash, preview.execution_epoch.runtime_program_hash,
            preview.execution_epoch.business_effective_at.date(),
            {key: value for key, value in preview.observed_facts.facts.items() if key not in edited_facts},
        )

    def intent_by_role(preview, role):
        return {entry.citation.subject.evidence_ref: entry.model_dump(mode="json")
                for entry in preview.decision_intent or () if entry.role == role}

    basis = comparison_basis(baseline)
    objective_refs = [objective.evidence_ref for objective in command.objectives]
    confirmed = intent_by_role(baseline, "OBJECTIVE")
    if not set(objective_refs) <= confirmed.keys():
        raise ValueError("TENDER_COMPARISON_CONFIRMED_OBJECTIVES_REQUIRED")
    definitions = [confirmed[ref] for ref in objective_refs]
    priority = command.priority
    preference = None
    if priority is not None:
        preference = intent_by_role(baseline, "PREFERENCE").get(priority.preference_evidence_ref)
        if preference is None:
            raise ValueError("TENDER_COMPARISON_CONFIRMED_PREFERENCE_REQUIRED")

    rows = []
    scores = {}
    allocations = set()
    fixed_roles = ("ASSUMPTION", "POTENTIAL_CONSTRAINT")
    fixed_intent = [intent_by_role(baseline, role) for role in fixed_roles]
    for index, (alternative, preview) in enumerate(zip(command.alternatives, previews, strict=True)):
        weighted = preview.weighted_scenario
        if (preview.pin() != alternative.scenario or weighted is None
                or weighted.selection != selection or comparison_basis(preview) != basis):
            raise ValueError("TENDER_COMPARISON_COMMON_BASIS_REQUIRED")
        if [intent_by_role(preview, role) for role in fixed_roles] != fixed_intent:
            raise ValueError("TENDER_COMPARISON_ASSUMPTIONS_CHANGED")
        allocation = tuple(preview.observed_facts.facts[axis]
                           for axis in (selection.price_fact_ref, selection.second_fact_ref))
        if allocation in allocations:
            raise ValueError("TENDER_COMPARISON_DUPLICATE_ALLOCATION")
        allocations.add(allocation)
        objectives = intent_by_role(preview, "OBJECTIVE")
        if [objectives.get(ref) for ref in objective_refs] != definitions:
            raise ValueError("TENDER_COMPARISON_CONFIRMED_OBJECTIVES_CHANGED")
        if preference is not None and intent_by_role(preview, "PREFERENCE").get(
                priority.preference_evidence_ref) != preference:
            raise ValueError("TENDER_COMPARISON_CONFIRMED_PREFERENCE_CHANGED")

        values = [alternative.values.get(ref) for ref in objective_refs]
        row = {
            "scenario": alternative.scenario.model_dump(mode="json"),
            "values": dict(zip(objective_refs, values, strict=True)),
            "slice_applicability": weighted.applicability,
            "slice_outcome": weighted.outcome,
            "allocation_basis_points": {
                selection.price_fact_ref: allocation[0], selection.second_fact_ref: allocation[1],
            },
        }
        rows.append(row)
        if weighted.accepted is None:
            row["status"] = "UNRESOLVED_FEASIBILITY"
        elif not weighted.accepted:
            row["status"] = "INFEASIBLE_IN_SLICE"
        elif any(value is None for value in values):
            row["status"] = "MISSING_OBJECTIVE_VALUES"
        else:
            scores[index] = tuple(
                value if objective.direction == "MAXIMIZE" else -value
                for objective, value in zip(command.objectives, values, strict=True)
            )
            row["status"] = "NONDOMINATED"

    for index, score in scores.items():
        for other_index, other_score in scores.items():
            if other_index != index and all(other >= value for other, value in zip(other_score, score, strict=True)) and other_score != score:
                rows[index]["status"] = "DOMINATED"
                rows[index]["dominated_by"] = rows[other_index]["scenario"]
                break
    frontier = [index for index in scores if rows[index]["status"] == "NONDOMINATED"]
    incomplete = any(row["status"] in {"UNRESOLVED_FEASIBILITY", "MISSING_OBJECTIVE_VALUES"} for row in rows)
    preferred = []
    if priority is not None and frontier and not incomplete:
        axis = objective_refs.index(priority.objective_evidence_ref)
        best = max(scores[index][axis] for index in frontier)
        preferred = [rows[index]["scenario"] for index in frontier if scores[index][axis] == best]
    result = {
        "scope": "FINITE_WEIGHTED_ALLOCATION_SLICE",
        "value_basis": "OPERATOR_ASSESSED_COUNTERFACTUAL",
        "status": "INCOMPLETE" if incomplete else "COMPARED" if frontier else "NO_FEASIBLE_ALTERNATIVE",
        "objectives": [{**objective.model_dump(mode="json"), "confirmed_intent": definition}
                       for objective, definition in zip(command.objectives, definitions, strict=True)],
        "alternatives": rows,
        "frontier": [rows[index]["scenario"] for index in frontier],
        "preference": preference,
        "priority": priority.model_dump(mode="json") if priority is not None else None,
        "recommended": preferred,
    }
    return {**result, "comparison_hash": "sha256:" + content_hash(result)}



def comparison_priority_options(result, previews):
    """Explain material priority choices without changing the replayed result."""
    if result["status"] != "COMPARED" or result["priority"] is not None or len(result["frontier"]) < 2:
        return None
    frontier = [row for row in result["alternatives"] if row["status"] == "NONDOMINATED"]
    options = []
    for objective in result["objectives"]:
        ref = objective["evidence_ref"]
        choose = max if objective["direction"] == "MAXIMIZE" else min
        best = choose(row["values"][ref] for row in frontier)
        options.append({
            "objective_evidence_ref": ref,
            "recommended": [row["scenario"] for row in frontier if row["values"][ref] == best],
        })
    if all(option["recommended"] == options[0]["recommended"] for option in options):
        return None

    preferences = [{entry.citation.subject.evidence_ref: entry
                    for entry in preview.decision_intent or () if entry.role == "PREFERENCE"}
                   for preview in previews]
    common = [ref for ref, entry in preferences[0].items()
              if all(candidate.get(ref) == entry for candidate in preferences[1:])]
    return {"options": options, "preference_evidence_refs": common}


def replay_comparison(owner, ctx, command, *, include_priority_options=False):
    previews = tuple(owner.reopen(ctx, row.scenario) for row in command.alternatives)
    result = compare_tender_scenarios(command, previews)
    if include_priority_options:
        priority_options = comparison_priority_options(result, previews)
        if priority_options is not None:
            result = {**result, "priority_options": priority_options}
    return result, previews[0]


def verify_comparison_choice(command, result):
    if result["comparison_hash"] != command.expected_comparison_hash:
        raise ValueError("TENDER_COMPARISON_STALE_RESULT")
    selected = command.selected.model_dump(mode="json")
    if not any(row["scenario"] == selected and row["status"] in {"NONDOMINATED", "DOMINATED"}
               for row in result["alternatives"]):
        raise ValueError("TENDER_COMPARISON_CHOICE_REQUIRES_FEASIBLE_ASSESSED_ALTERNATIVE")


def save_comparison(owner, ctx, command):
    from contracts.tender_dev_preview import SavedTenderScenarioComparisonV1

    scope = owner._scope(ctx)
    review = owner.review
    operation = dict(**scope, actor_ref=ctx.user_id, operation="TENDER_SCENARIO_COMPARISON",
                     request_id=command.request_id,
                     request_hash="sha256:" + content_hash({
                         "session_ref": review._session, "command": command.model_dump(mode="json"),
                     }))
    prior = owner.store.get_operation_result(**operation, artifact_kind=SavedTenderScenarioComparisonV1.KIND)
    if prior is not None:
        return reopen_comparison(owner, ctx, prior)
    result, baseline = replay_comparison(owner, ctx, command.comparison)
    verify_comparison_choice(command, result)
    cursor = review._cursor(ctx)

    def current_target():
        selected = review._cursor(ctx)
        if selected.revision != cursor.revision:
            raise ValueError("DEV_PREVIEW_STALE_CONTEXT")
        return review._target(ctx, selected, baseline.target_artifact_pin, baseline.preparation_pin)

    saved = SavedTenderScenarioComparisonV1.create(
        **review._basis(ctx, current_target()), choice=command.model_dump(mode="json"),
        result=result, request_id=command.request_id, idempotency_key=command.request_id,
    )
    winner = owner.store.put_many_with_operation_result(
        **operation, artifacts=(saved,), result_pin=saved.pin(), verify_before_commit=current_target,
    )
    return review._get(ctx, winner, SavedTenderScenarioComparisonV1)


def reopen_comparison(owner, ctx, pin):
    from contracts.tender_dev_preview import SavedTenderScenarioComparisonV1

    owner._scope(ctx)
    saved = owner.review._get(ctx, pin, SavedTenderScenarioComparisonV1)
    result, baseline = replay_comparison(owner, ctx, saved.choice.comparison)
    verify_comparison_choice(saved.choice, result)
    if (saved.result != result or saved.target_artifact_pin != baseline.target_artifact_pin
            or saved.preparation_pin != baseline.preparation_pin):
        raise ValueError("TENDER_COMPARISON_REPLAY_MISMATCH")
    return saved


def list_comparisons(owner, ctx):
    from contracts.tender_dev_preview import SavedTenderScenarioComparisonV1

    owner._scope(ctx)
    review = owner.review
    target = review._target(ctx, review._cursor(ctx))
    if target is None:
        return []
    return [
        {"pin": item.pin().model_dump(mode="json"), "selected": item.choice.selected.model_dump(mode="json"),
         "recorded_at": item.recorded_at}
        for row in review._rows(ctx, target[0].artifact_pin, "tender_scenario_comparison.v1", 100,
                                preparation_pin=target[0].preparation_pin)
        for item in [SavedTenderScenarioComparisonV1.model_validate_json(row[0])]
    ]
