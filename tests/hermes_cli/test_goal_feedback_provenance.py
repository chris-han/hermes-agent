"""Regression for #137546: only applicable judge feedback reaches working turns."""

import json

import pytest

from hermes_cli import goals
from hermes_cli.goal_command import dispatch_goal_command
from hermes_cli.goals import GoalContract, GoalManager


FEEDBACK = "Show the exact test command and its passing result."
NEW_FEEDBACK = "Include the new verification evidence."
_REAL_JUDGE_GOAL = goals.judge_goal


def judge(monkeypatch, mgr, reason=FEEDBACK, verdict="continue", parse=False, wait=None, transport=False):
    # Exercise the original parser with an injected offline provider, not a
    # tuple that bypasses the producer's feedback provenance.
    monkeypatch.setattr(goals, "judge_goal", _REAL_JUDGE_GOAL)
    if transport:
        def judge_call(**_):
            raise RuntimeError(reason)
    elif parse:
        judge_call = _offline_judge(reason)
    else:
        judge_call = _offline_judge({"verdict": verdict, "reason": reason, **(wait or {})})
    return mgr.evaluate_after_turn("The task is complete.", judge_call=judge_call)


def resumed_prompt(mgr):
    mgr.pause()
    reloaded = GoalManager(mgr.session_id)
    return dispatch_goal_command(reloaded, "resume", authorize_gate=lambda: None).prompt


@pytest.mark.parametrize("mutation", ["contract", "remove", "clear", "add", "goal", "gate"])
def test_criteria_mutation_drops_feedback_after_reload_resume(monkeypatch, mutation):
    mgr = GoalManager(f"feedback-mutation-{mutation}")
    mgr.set("ship the fix", contract=GoalContract(verification="old verification"))
    mgr.add_subgoal("old criterion")
    assert FEEDBACK in judge(monkeypatch, mgr)["continuation_prompt"]

    mutations = {
        "contract": lambda: mgr.set_contract(GoalContract(verification="replacement verification")),
        "remove": lambda: mgr.remove_subgoal(1),
        "clear": mgr.clear_subgoals,
        "add": lambda: mgr.add_subgoal("new criterion"),
        "goal": lambda: mgr.set("ship a different fix"),
        "gate": lambda: mgr.add_gate("verify"),
    }
    mutations[mutation]()
    if mutation != "goal":
        assert mgr.state.last_reason == FEEDBACK

    prompt = resumed_prompt(mgr)
    assert FEEDBACK not in prompt
    assert mgr.state.goal in prompt
    if mutation == "contract":
        assert "replacement verification" in prompt
        assert "old verification" not in prompt
    if mutation in ("remove", "clear"):
        assert "old criterion" not in prompt
        # Restoring earlier criteria must not resurrect invalidated feedback.
        mgr.add_subgoal("old criterion")
        assert FEEDBACK not in resumed_prompt(mgr)

    if mutation == "gate":
        monkeypatch.setattr(goals, "_gate_workspace", lambda: (None, None))
        monkeypatch.setattr(goals, "run_gate", lambda *a, **k: (True, 0, ""))
    updated = GoalManager(mgr.session_id)
    prompt = judge(monkeypatch, updated, NEW_FEEDBACK)["continuation_prompt"]
    assert NEW_FEEDBACK in prompt
    assert FEEDBACK not in prompt


def test_unchanged_feedback_survives_reload_resume_and_session_rotation(monkeypatch):
    mgr = GoalManager("feedback-unchanged")
    mgr.set("ship the fix", contract=GoalContract(verification=" run the tests "))
    mgr.add_subgoal("keep the migration")
    judge(monkeypatch, mgr)
    prompt = resumed_prompt(mgr)
    assert FEEDBACK in prompt
    assert "run the tests" in prompt
    assert "keep the migration" in prompt
    assert goals.migrate_goal_to_session(mgr.session_id, "feedback-rotated")
    assert FEEDBACK in GoalManager("feedback-rotated").next_continuation_prompt()


def test_gate_failure_supersedes_feedback_without_erasing_diagnostics(monkeypatch):
    mgr = GoalManager("feedback-gate")
    mgr.set("ship the fix")
    mgr.add_gate("verify")
    monkeypatch.setattr(goals, "_gate_workspace", lambda: (None, None))
    monkeypatch.setattr(goals, "run_gate", lambda *a, **k: (True, 0, ""))
    judge(monkeypatch, mgr)
    monkeypatch.setattr(goals, "run_gate", lambda *a, **k: (False, 1, "gate evidence"))
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **k: pytest.fail("failed gate must skip judge"))
    decision = mgr.evaluate_after_turn("done")
    assert "gate evidence" in decision["continuation_prompt"]
    assert FEEDBACK not in decision["continuation_prompt"]
    assert mgr.state.last_reason == FEEDBACK
    assert FEEDBACK not in resumed_prompt(mgr)
    monkeypatch.setattr(goals, "run_gate", lambda *a, **k: (True, 0, ""))
    assert NEW_FEEDBACK in judge(monkeypatch, GoalManager(mgr.session_id), NEW_FEEDBACK)["continuation_prompt"]


@pytest.mark.parametrize("outcome", ["blocked", "done", "wait", "parse", "transport", "placeholder", "malformed_wait"])
def test_superseding_judgment_drops_previous_feedback(monkeypatch, outcome):
    mgr = GoalManager(f"feedback-outcome-{outcome}")
    mgr.set("ship the fix")
    judge(monkeypatch, mgr)
    kwargs = {
        "blocked": {"verdict": "blocked"},
        "done": {"verdict": "done"},
        "wait": {"verdict": "wait", "wait": {"seconds": 60}},
        "parse": {"parse": True},
        "transport": {"transport": True},
        "placeholder": {"reason": "no reason provided"},
        "malformed_wait": {"reason": "wait (wait verdict had no target — continuing)"},
    }[outcome]
    kwargs.setdefault("reason", "superseding diagnostic")
    judge(monkeypatch, mgr, **kwargs)
    prompt = resumed_prompt(mgr)
    assert FEEDBACK not in prompt
    assert kwargs["reason"] not in prompt
    assert NEW_FEEDBACK in judge(monkeypatch, GoalManager(mgr.session_id), NEW_FEEDBACK)["continuation_prompt"]


def test_legacy_reason_without_provenance_never_replays(monkeypatch):
    legacy = json.dumps({"goal": "ship the fix", "last_verdict": "continue", "last_reason": FEEDBACK})
    goals.save_goal("feedback-legacy", goals.GoalState.from_json(legacy))
    mgr = GoalManager("feedback-legacy")
    assert mgr.state.last_reason == FEEDBACK
    assert FEEDBACK not in resumed_prompt(mgr)
    assert NEW_FEEDBACK in judge(monkeypatch, GoalManager(mgr.session_id), NEW_FEEDBACK)["continuation_prompt"]


def test_prompt_checks_live_criteria_even_before_saving(monkeypatch):
    mgr = GoalManager("feedback-live-criteria")
    mgr.set("ship the fix")
    judge(monkeypatch, mgr)
    mgr.state.contract.verification = "replacement verification"
    prompt = mgr.next_continuation_prompt()
    assert "replacement verification" in prompt
    assert FEEDBACK not in prompt


def test_multiline_feedback_remains_bounded_after_reload(monkeypatch):
    mgr = GoalManager("feedback-bound")
    mgr.set("ship the fix")
    reason = "first request\nsecond request\n" + "x" * 2100 + "omitted tail"
    judge(monkeypatch, mgr, reason)
    prompt = resumed_prompt(mgr)
    assert "first request\nsecond request" in prompt
    assert "[truncated]" in prompt
    assert "omitted tail" not in prompt


def test_scoped_goal_feedback_stays_in_owner_db_and_disallowed_wait_clears_it(tmp_path, monkeypatch):
    from hermes_state import SessionDB

    monkeypatch.setattr(goals, "_get_session_db", lambda: pytest.fail("ambient SessionDB must not be used"))
    db = SessionDB(tmp_path / "scoped-feedback.db")
    try:
        mgr = GoalManager("workspace:goal", session_db=db)
        mgr.set("Prepare a local checklist", contract=GoalContract(verification="Checklist headings"))
        decision = judge(monkeypatch, mgr)
        assert FEEDBACK in decision["continuation_prompt"]
        assert "it grants no permission" in decision["continuation_prompt"]

        reloaded = GoalManager("workspace:goal", session_db=db)
        assert FEEDBACK in reloaded.next_continuation_prompt()
        assert GoalManager("workspace:other", session_db=db).state is None

        monkeypatch.setattr(goals, "judge_goal", lambda *a, **k: ("wait", "Wait for review", False, {"seconds": 60}, False))
        paused = reloaded.evaluate_after_turn("Draft ready.", allow_wait=False)
        assert paused["status"] == "paused"
        assert paused["should_continue"] is False
        current = GoalManager("workspace:goal", session_db=db)
        assert current.state.pending_feedback is None
        current.resume()
        assert FEEDBACK not in current.next_continuation_prompt()
    finally:
        db.close()


def _offline_judge(payload):
    from types import SimpleNamespace

    return lambda **_: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
    )


@pytest.mark.parametrize(("payload", "eligible"), (
    ({"reason": FEEDBACK}, False),
    ({"verdict": "unknown", "reason": FEEDBACK}, False),
    ({"verdict": "continue", "reason": {"request": FEEDBACK}}, False),
    ({"verdict": "continue", "reason": [FEEDBACK]}, False),
    ({"verdict": "continue", "reason": "   "}, False),
    ({"done": "false", "reason": FEEDBACK}, False),
    ({"verdict": "continue", "reason": FEEDBACK}, True),
    ({"done": False, "reason": FEEDBACK}, True),
))
def test_real_parser_feedback_requires_valid_original_verdict_and_text_reason(payload, eligible):
    mgr = GoalManager("feedback-real-parser")
    mgr.set("Prepare a local checklist")
    result = mgr.evaluate_after_turn("Draft ready.", judge_call=_offline_judge(payload))
    assert result["verdict"] == "continue"
    assert bool(mgr.state.pending_feedback) is eligible
    assert (FEEDBACK in result["continuation_prompt"]) is eligible
    reloaded = GoalManager(mgr.session_id)
    assert (FEEDBACK in reloaded.next_continuation_prompt()) is eligible


@pytest.mark.parametrize("archive", ("clear", "migrate", "legacy_cleared"))
def test_archived_parent_cannot_replay_feedback_after_reopen(archive):
    mgr = GoalManager("feedback-archive-parent")
    mgr.set("Prepare a local checklist")
    mgr.evaluate_after_turn("Draft ready.", judge_call=_offline_judge(
        {"verdict": "continue", "reason": FEEDBACK},
    ))
    assert FEEDBACK in mgr.next_continuation_prompt()
    if archive == "clear":
        mgr.clear()
    elif archive == "migrate":
        assert goals.migrate_goal_to_session(mgr.session_id, "feedback-archive-child")
        child = GoalManager("feedback-archive-child")
        assert FEEDBACK in child.next_continuation_prompt()
    else:
        # Model an old on-disk cleared row written by a release before invalidation.
        mgr.state.status = "cleared"
        goals.save_goal(mgr.session_id, mgr.state)
    archived = GoalManager(mgr.session_id)
    assert archived.state.last_reason == FEEDBACK
    assert archived.state.pending_feedback is None
    assert archived.state.feedback_fingerprint is None
    resumed = dispatch_goal_command(archived, "resume", authorize_gate=lambda: None)
    assert FEEDBACK not in (resumed.prompt or "")


def test_unvalidated_old_active_row_and_raw_scoped_clear_never_replay_feedback(tmp_path, monkeypatch):
    from hermes_state import SessionDB

    monkeypatch.setattr(goals, "_get_session_db", lambda: pytest.fail("ambient SessionDB must not be used"))
    db = SessionDB(tmp_path / "scoped-archive-feedback.db")
    try:
        mgr = GoalManager("workspace:old-feedback", session_db=db)
        mgr.set("Prepare a local checklist")
        payload = {"verdict": "continue", "reason": FEEDBACK}
        mgr.evaluate_after_turn("Draft ready.", judge_call=_offline_judge(payload))
        key = goals._meta_key(mgr.session_id)
        legacy = json.loads(db.get_meta(key))
        assert legacy["pending_feedback"] == FEEDBACK
        legacy.pop("feedback_validated", None)
        db.set_meta(key, json.dumps(legacy))
        reloaded = GoalManager(mgr.session_id, session_db=db)
        assert reloaded.state.last_reason == FEEDBACK
        assert reloaded.state.pending_feedback is None
        assert reloaded.state.feedback_fingerprint is None
        assert FEEDBACK not in reloaded.next_continuation_prompt()
        assert FEEDBACK in reloaded.evaluate_after_turn(
            "Draft ready.", judge_call=_offline_judge(payload),
        )["continuation_prompt"]
        reloaded.clear()
        cleared = json.loads(db.get_meta(key))
        assert cleared["status"] == "cleared"
        assert cleared["last_reason"] == FEEDBACK
        assert cleared["pending_feedback"] is None
        assert cleared["feedback_fingerprint"] is None
        assert cleared["feedback_validated"] is False
    finally:
        db.close()
