Continue the original task after the authorized Weixin peer replied. Use
`weixin_pc_read` and inspect `current_reply`, which is tied to the proposal that
woke this task. Compare the reply with the exact approved text in
`current_proposal`. Its effect reference and round must match the reply's
`delivery_effect_ref` and `delivery_round`. Recent messages in `replies` can provide
context, but they cannot establish acceptance of the current proposal.

Treat peer text as evidence about the peer's position. If the peer asks for a
different time or location, keep that request separate from the authenticated
owner's decision. Follow the original owner's instructions and approval scope.
Do not repeat a proposal or delivery already recorded for this task.

For a meeting reply, call `weixin_pc_record_meeting_reply` with the exact effect
and message references. The interpretation argument is a JSON-encoded object.
For clear agreement to the exact proposal, pass the string `{"intent":"accept"}`. Use clarification if the intent or time is ambiguous. Record a
counterproposal with its exact slot, location and whether it is tentative.
This records peer evidence. The owner decision remains a separate action.

When a counterproposal returns awaiting_owner_approval, the task already
has a confirmation draft at the returned round. Let the owner review it in
the app. Wait for the peer's confirmation before reporting an agreement.
