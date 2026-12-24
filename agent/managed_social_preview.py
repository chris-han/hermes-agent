"""Reuse the existing native Social draft lifecycle on a Cloud managed turn.

The worker proposes actions. The actual signed origin-owner host owns viewer
observations, once approval, reservations and one-shot native dispatch.
"""

import json

from agent.desktop_browser_target import BrowserTurnState, failure, parse_result
from gateway.desktop_browser_turn import act_live


def wire_managed_social_draft(agent, controls, scope, store):
    incumbent = getattr(agent, "drive_preview_callback", None)
    state = None

    def raw_act(query):
        # The worker never passes native grants to the viewer. Only the host
        # can attach a permit from its signed receipt and consume it once.
        stripped = {
            key: value
            for key, value in query.items()
            if key
            not in ("word_input_authorized", "word_input_receipt", "word_draft_witness")
        }
        return controls.social_preview("preview.act", stripped)

    def authorize(pin, expected, action="reserve_import"):
        return (
            controls.social_preview(
                "social.approval",
                {"word_input": pin, "expected_binding": expected, "action": action},
            )
            == "once"
        )

    def reserve(
        pin, expected, action="reserve_import", *, witness=None, draft_ref=None
    ):
        return store.social_draft_receipt(
            {
                "pin": pin,
                "expected_page": expected,
                "action": action,
                "witness": witness,
                "draft_ref": draft_ref,
            }
        )

    def drive(payload):
        nonlocal state
        payload = dict(payload or {})
        action = payload.get("action")
        if action not in {
            "pin_word",
            "import_word",
            "verify_word_preview",
            "save_word_draft",
            "observe_word_draft_listing",
            "verify_word_draft_readback",
            "open_word_draft_listing",
            "open_verified_word_draft",
        }:
            return (
                incumbent(payload)
                if callable(incumbent)
                else json.dumps(failure("PANE_UNAVAILABLE"))
            )
        if store is None and action != "pin_word":
            return json.dumps(failure("WORD_INPUT_AUTHORITY_UNAVAILABLE"))
        if controls.stopped.is_set():
            return json.dumps(failure("STALE_TARGET"))
        if state is None:
            if action != "pin_word":
                return json.dumps(failure("WORD_INPUT_AUTHORITY_UNAVAILABLE"))
            context = parse_result(controls.social_preview("preview.context", {}))
            binding = (
                context.get("binding")
                if isinstance(context, dict) and context.get("success") is True
                else None
            )
            canonical = scope["session_id"]
            if (
                not isinstance(binding, dict)
                or binding.get("session_id")
                not in (canonical, canonical.partition(":")[2])
                or not binding.get("session_id")
            ):
                return json.dumps(failure("WRONG_OWNER"))
            selected = BrowserTurnState(
                session_id=binding["session_id"],
                generation=scope["generation"],
                turn_id=scope["execution_id"],
                target_kind="VISIBLE_PANE",
                live_check=lambda: not controls.stopped.is_set(),
            )
            state_error = selected.accept_page(context, refresh=False)
            if state_error:
                return json.dumps(state_error)
            state = selected
        if action in {
            "import_word",
            "save_word_draft",
            "observe_word_draft_listing",
            "verify_word_draft_readback",
            "open_word_draft_listing",
            "open_verified_word_draft",
        }:
            # The same native Browser owner must inventory live elements to
            # establish the existing per-page mutation preflight. Expose no
            # generic model-driven click/type/navigation.
            inventory = act_live(
                state,
                lambda query: controls.social_preview("preview.read", query),
                raw_act,
                {"action": "elements"},
            )
            verified = parse_result(inventory)
            if not isinstance(verified, dict) or verified.get("success") is not True:
                return json.dumps(failure("WORD_INPUT_AUTHORITY_UNAVAILABLE"))
        return act_live(
            state,
            lambda query: controls.social_preview("preview.read", query),
            raw_act,
            payload,
            authorize_word_input=None if store is None else authorize,
            reserve_word_input=None if store is None else reserve,
        )

    agent.drive_preview_callback = drive
