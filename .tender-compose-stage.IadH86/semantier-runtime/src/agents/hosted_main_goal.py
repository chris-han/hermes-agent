"""Native goal commands owned by the signed Main conversation turn."""

import asyncio

from agents.hosted_terminal import call_hosted_goal_judge


HOSTED_GOAL_TIMEOUT = 240
_GOAL_OUTPUT_LIMIT = 12000


def goal_arguments(message):
    tokens = message.strip().split(maxsplit=1)
    if tokens and tokens[0].lower() == "/goal":
        return tokens[1] if len(tokens) > 1 else ""
    return None


async def run_hosted_main_goal(
    guard, boundary, route, command, history, cancelled, invoke, on_delta,
):
    """Run native continuation within the caller's admitted Main turn and lease."""
    from hermes_cli.goal_command import dispatch_goal_command
    from hermes_cli.goals import GoalManager

    manager = await asyncio.to_thread(GoalManager, guard.session_id, session_db=guard.db)
    verb = command.split(maxsplit=1)
    if verb and verb[0].lower() in {"draft", "wait"}:
        return "This goal command is unavailable in hosted Main.", {}
    result = await asyncio.to_thread(
        dispatch_goal_command, manager, command,
        authorize_gate=lambda: "Shell quality gates are unavailable in hosted Main.",
    )
    progress = []
    usage = {}
    output_size = 0

    def publish(text, *, ceiling=_GOAL_OUTPUT_LIMIT):
        nonlocal output_size
        if text and output_size < ceiling:
            text = ("\n\n" if progress else "") + text
            remaining = ceiling - output_size
            if len(text) > remaining:
                text = text[: remaining - 1] + "…"
            progress.append(text)
            output_size += len(text)
            if on_delta is not None and not cancelled.is_set():
                on_delta(text)

    publish(result.output, ceiling=_GOAL_OUTPUT_LIMIT - 1024)
    prompt = result.prompt
    if prompt and manager.state.gates:
        await asyncio.to_thread(manager.pause, reason="shell quality gates unavailable in hosted Main")
        publish(await asyncio.to_thread(manager.status_line))
        prompt = None

    task_context = {
        "task_id": guard.effect_id, "root_run_id": guard.effect_id, "run_id": guard.attempt_id,
    }
    try:
        while prompt:
            if cancelled.is_set():
                raise InterruptedError("hosted goal cancelled")
            response, counted = await invoke(route, guard.session_id, prompt, history)
            history = [*history, {"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
            for name, count in counted.items():
                usage[name] = usage.get(name, 0) + count
            publish(response, ceiling=_GOAL_OUTPUT_LIMIT - 1024)
            judge_failure = None
            judge_usage = None

            def judge_call(**kwargs):
                nonlocal judge_failure, judge_usage
                try:
                    reply = call_hosted_goal_judge(
                        boundary, route, cancelled, task_context=task_context,
                        request_id=f"{guard.effect_id}:{manager.state.turns_used}", **kwargs,
                    )
                    judge_usage = getattr(reply, "usage", None)
                    return reply
                except Exception as exc:
                    judge_failure = exc
                    raise

            decision = await asyncio.to_thread(
                manager.evaluate_after_turn, response, judge_call=judge_call, allow_wait=False,
            )
            for key, field in (
                ("input_tokens", "prompt_tokens"),
                ("output_tokens", "completion_tokens"),
                ("total_tokens", "total_tokens"),
            ):
                count = getattr(judge_usage, field, None)
                if type(count) is int and count >= 0:
                    usage[key] = usage.get(key, 0) + count
            if cancelled.is_set():
                raise InterruptedError("hosted goal cancelled")
            if judge_failure is not None:
                await asyncio.to_thread(manager.pause, reason="hosted goal judge unavailable")
                publish(await asyncio.to_thread(manager.status_line))
                break
            prompt = decision["continuation_prompt"] if decision["should_continue"] else None
            if prompt and output_size >= _GOAL_OUTPUT_LIMIT - 1024:
                await asyncio.to_thread(manager.pause, reason="hosted response limit reached")
                publish(await asyncio.to_thread(manager.status_line))
                break
            publish(decision["message"])
    except (asyncio.CancelledError, Exception):
        if manager.is_active():
            reason = "stopped by user or deadline" if cancelled.is_set() else "hosted goal turn interrupted"
            await asyncio.to_thread(manager.pause, reason=reason)
        raise
    return "".join(progress), usage
