"""Link one completed microphone utterance to the normal Chat admission and settlement."""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

from gateway.config import Platform
from gateway.session_contract import Submission
from gateway.session_results import admission_result
from gateway.session_surface import valid_native_utterance
from hermes_state_runtime import get_session_admission

from .history import DialogueHistory
from .speech import task_text, trusted_text


def identity_projection(soul):
    """Bounded declarative identity, not the full agent prompt or policy."""
    if not isinstance(soul, str):
        return ""
    for line in soul.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        # Only explicit identity and conversational-voice declarations cross
        # this seam, not free-form instructions, code, links or role markers.
        match = re.fullmatch(
            r"(?:You are [^.!?<>`\[\]{}]{1,160}\.(?: Your voice is [^.!?<>`\[\]{}]{1,80}\.)?"
            r"|你是[^。！？<>`\[\]{}]{1,160}。(?:你的语气是[^。！？<>`\[\]{}]{1,80}。)?)",
            line.strip(),
        )
        if match:
            try:
                return trusted_text(match.group())
            except ValueError:
                return ""
        break
    return ""


@dataclass(frozen=True, slots=True)
class Turn:
    epoch: str
    origin: int
    request: str
    admission: str = ""


@dataclass(frozen=True, slots=True)
class ReleasedAnswer:
    """A released answer can share the durable assistant row's presentation."""
    assistant_row_id: int | None = None

    @classmethod
    def from_turn(cls, persisted):
        if isinstance(persisted, dict) and persisted.get("complete") is True:
            row = persisted.get("final_assistant_row_id")
            rows = persisted.get("row_ids")
            if (type(row) is int and row > 0 and isinstance(rows, list)
                    and any(type(value) is int and value == row for value in rows)):
                return cls(row)
        return cls()


class Chat:
    """Bound by the same authenticated native transport as the attached Desktop."""

    def __init__(self, connection, ref, *, active=lambda: True):
        self.connection = connection
        self.owner = connection.authority
        self.actor, self.ref = connection.actor, ref
        self.instance, self.term = self.owner.instance_id, self.owner.epoch
        self.active = active
        self.epoch = self.language = self.current = None
        self._prepared = self._reviewed = None
        self.latest = -1
        self.dialogue_history = DialogueHistory(self)

    async def stage_dialogue(self, origin, *, user=None, assistant=None, close=False, playback=None):
        from gateway.session_runtime_workers import tracked_write

        return await tracked_write(self.owner, lambda: self.dialogue_history.stage(
            origin, user, assistant, close, playback))

    async def project_dialogue(self):
        from gateway.session_runtime_workers import tracked_write

        return await tracked_write(self.owner, self.dialogue_history.project)

    def verify(self):
        owner, actor = self.owner, self.actor
        if (not self.connection.native_owner or self.connection.actor != actor
                or owner.instance_id != self.instance or owner.epoch != self.term
                or owner.retiring or owner.runner._draining):
            raise PermissionError("native chat unavailable")
        for right in ("session:read", "session:submit"):
            owner.authorize(actor, self.ref, right)
        live = owner.sessions[self.ref.session_id]
        if (not live.source or live.source.platform != Platform.LOCAL or not any(
                member.subject == actor.subject and member.profile_id == actor.profile_id
                and member.transport_id != actor.transport_id
                for member in live.subscribers.values())):
            raise PermissionError("no matching active chat")

    def ended_history(self):
        """A successful End may finish only this local actor's scoped record."""
        from types import SimpleNamespace

        self.verify()
        owner, actor, ref = self.owner, self.actor, self.ref
        instance, term = self.instance, self.term
        live = owner.sessions[ref.session_id]

        def verify():
            if (owner.sessions.get(ref.session_id) is not live or owner.instance_id != instance
                    or owner.epoch != term or owner.retiring or owner.retired or owner.runner._draining
                    or not live.source or live.source.platform != Platform.LOCAL
                    or live.source.user_id != actor.subject):
                raise PermissionError("retired Live record owner")
            for capability in ("session:read", "session:submit"):
                owner.authorize(actor, ref, capability)

        verify()
        return DialogueHistory(SimpleNamespace(owner=owner, actor=actor, ref=ref, term=term, verify=verify))

    def history(self):
        from gateway.session_local_recovery import local_history
        from hermes_state_message_projection import native_playback_progress

        self.verify()
        # Only actual dialogue is scene context. Never insert tool frames or
        # replace the selected language prefix with a client's instructions.
        recent = []
        for row in local_history(self.owner, self.ref)[-12:]:
            role = row.get("role")
            if role not in ("user", "assistant"):
                continue
            try:
                words = trusted_text(row.get("content"))
            except ValueError:
                continue
            entry = {"role": role, "text": words}
            playback = (row.get("display_metadata") or {}).get("native_playback")
            if role == "assistant" and playback:
                if not row.get("display_kind") and not row.get("tool_calls") and native_playback_progress(playback):
                    continue
                entry["playback"] = playback["state"]
            recent.append(entry)
        # A local pair can be staged while the same session's canonical task
        # writer is busy; never make the native model forget it on reconnect.
        for _, pending in self.dialogue_history.pending():
            for role in ("user", "assistant"):
                if pending.get(role):
                    entry = {"role": role, "text": pending[role]}
                    if role == "assistant" and pending.get("playback"):
                        if native_playback_progress(pending["playback"]):
                            continue
                        entry["playback"] = pending["playback"]["state"]
                    recent.append(entry)
        # A Chat answer stays in its canonical message. A device observation
        # adds no second assistant turn or implied acknowledgement.
        delivery = self.dialogue_history.last_delivery()
        if delivery:
            recent.append({"kind": "task_result_audio", "playback": delivery["state"]})
        return json.dumps(recent[-12:], ensure_ascii=False, separators=(",", ":")) if recent else ""

    def backend_model(self):
        """Only the selected model label from this authenticated Chat may cross."""
        from gateway.session_local import local_session_info

        self.verify()
        name = local_session_info(self.owner, self.ref).get("model")
        if isinstance(name, str) and re.fullmatch(
                r"(?:[A-Za-z0-9][A-Za-z0-9_.-]{0,40}/)?[A-Za-z0-9][A-Za-z0-9._:-]{0,95}", name):
            return name
        return ""

    def persona(self):
        """Same scanned SOUL authority as Hermes, pinned to this Chat's profile."""
        from agent.prompt_builder import DEFAULT_AGENT_IDENTITY, load_soul_md
        from hermes_cli.profiles import read_profile_meta

        self.verify()
        home = Path(self.ref.profile_id)
        identity = identity_projection(load_soul_md(home_override=home))
        if identity:
            return identity
        # Unstructured SOUL cannot be projected wholesale. The existing
        # profile display name is presentation metadata, not a new authority.
        name = read_profile_meta(home).get("display_name", "")
        if isinstance(name, str) and re.fullmatch(r"[^.!?。！？<>`\[\]{}\r\n]{1,80}", name):
            return trusted_text(f"You are {name}.")
        return identity_projection(DEFAULT_AGENT_IDENTITY)

    def start(self, epoch, language):
        self.verify()
        if self.epoch or not epoch or language not in ("zh", "en"):
            raise ValueError("invalid voice activation")
        self.epoch, self.language, self.latest = epoch, language, -1

    def invalidate(self):
        # Withdrawing a presentation never undoes a committed Chat operation.
        self.current = self._prepared = self._reviewed = None

    def end(self):
        self.invalidate()
        self.epoch = self.language = None

    def _check_live(self, turn):
        if (turn is not self.current or self.epoch != turn.epoch or not self.active()
                or self.owner.retired or self.owner.epoch != self.term):
            raise PermissionError("voice lease retired")
        # The Desktop may have detached while waiting for the session writer.
        self.verify()

    @dataclass(frozen=True, slots=True)
    class _Control:
        # The immutable Turn also binds the voice epoch, request and admission.
        turn: Turn
        authority_epoch: int
        status: str
        execution_generation: int | None

    _reviewed: _Control | None = None

    def _control_record(self, turn):
        # A control is optional and requires a published, current snapshot.
        # Never queue a stale intent behind projection or an in-flight commit.
        lock = self.owner.sessions[self.ref.session_id].event_stream.lock
        if not lock.acquire(blocking=False):
            return None
        try:
            receipt = self.owner.published_receipt(self.actor, self.ref, turn.admission)
            return receipt, get_session_admission(self.owner.db, admission_id=turn.admission)
        finally:
            lock.release()

    async def _control_receipt(self, turn):
        self._check_live(turn)
        self.owner.authorize(self.actor, self.ref, "session:control")
        record = await asyncio.to_thread(self._control_record, turn)
        self._check_live(turn)
        self.owner.authorize(self.actor, self.ref, "session:control")
        if record is None:
            return None
        receipt, row = record
        if (self.connection.authority is not self.owner or receipt.ref != self.ref
                or receipt.authority_epoch != self.term or receipt.admission_id != turn.admission
                or not row or row["principal_id"] != self.actor.subject
                or row["target_session_id"] != self.ref.session_id or row["request_id"] != turn.request
                or row["admission_id"] != turn.admission or row["owner_epoch"] != self.term):
            raise PermissionError("foreign voice control")
        # Published receipts can briefly mask a settled claim as started.
        # A control must agree with both views of the same admission.
        generation = receipt.execution_generation
        if (receipt.outcome is not None or row["status"] != receipt.status
                or row["generation"] != generation or receipt.status not in ("queued", "started")):
            return None
        if receipt.status == "started":
            if type(generation) is not int or generation <= 0:
                return None
            self.owner.check_approval_generation(self.ref.session_id, generation)
        elif generation is not None:
            return None
        return self._Control(turn, self.term, receipt.status, generation)

    async def control_snapshot(self, target):
        """Issue one server-side review for this exact turn and execution state."""
        from hermes_state_runtime import RuntimeStoreError

        self._reviewed = None
        turn = self.current
        if not turn or not turn.admission or type(target) is not int or target != turn.origin:
            return None
        try:
            self._reviewed = await self._control_receipt(turn)
        except RuntimeStoreError as error:
            if error.reason not in ("permission_denied", "stale_generation"):
                raise
        return self._reviewed

    async def _consume_control(self, snapshot):
        # Consume before yielding. A copied or already used review cannot act.
        if snapshot is None or snapshot is not self._reviewed or snapshot.turn is not self.current:
            return False
        self._reviewed = None
        return snapshot == await self._control_receipt(snapshot.turn)

    async def cancel(self, snapshot):
        """Distinguish a committed queue cancellation from a running Stop request."""
        from hermes_state_runtime import RuntimeStoreError

        if not await self._consume_control(snapshot):
            return None
        turn = snapshot.turn
        if snapshot.status == "queued":
            # Generic prompt.cancel follows a claim race with an interrupt.
            # Voice consent for the queued item must not cross that boundary.
            try:
                receipt = await self.owner.cancel_queued(self.actor, self.ref, turn.admission)
            except RuntimeStoreError as error:
                if error.reason == "stale_generation":
                    return None
                raise
            self._check_live(turn)
            if (receipt.ref == self.ref and receipt.admission_id == turn.admission
                    and receipt.authority_epoch == snapshot.authority_epoch
                    and receipt.execution_generation is None
                    and (receipt.status, receipt.outcome) == ("terminal", "cancelled")):
                return "cancelled"
            return None
        generation = snapshot.execution_generation
        handle = await self.connection.interrupt(self.ref, {"execution_generation": generation})
        self._check_live(turn)
        if (handle["authority_epoch"] == snapshot.authority_epoch and handle["instance_id"] == self.instance
                and handle["ref"] == {"profile_id": self.ref.profile_id, "session_id": self.ref.session_id}
                and handle["execution_generation"] == generation and handle["execution_state"] == "running"):
            return "interrupt_requested"
        return None

    def _utterance(self, stamp, frame):
        start, last, origin = stamp
        utterance = dict(epoch=self.epoch, start=start, last=last, end=origin, frame=frame, kind="task")
        if not valid_native_utterance(utterance) or self.latest >= start:
            raise ValueError("invalid or replayed utterance")
        return utterance

    async def steer(self, target, stamp, text, *, frame, snapshot):
        """A reviewed addition reaches only the voice claim that was shown."""
        from gateway.session_busy_controls import correct

        if (type(target) is not int or not await self._consume_control(snapshot)
                or target != snapshot.turn.origin or snapshot.status != "started"):
            return False
        self._utterance(stamp, frame)
        words = task_text(text)
        if words.startswith(("/", "／")):
            return False
        generation = snapshot.execution_generation
        # session.steer rechecks the generation under its stream lock. Do not
        # queue a new admission when there is no steerable running owner.
        self.latest = frame
        accepted = await correct(self.connection, self.ref, {
            "text": words, "execution_generation": generation,
        }, verb="steer")
        return (accepted["status"] == "queued" and accepted["authority_epoch"] == snapshot.authority_epoch
                and accepted["execution_generation"] == generation and accepted["text"] == words)

    async def submit(self, stamp, text, *, frame):
        """Only the server's closed evidence can call this, never a socket payload."""
        self.verify()
        value = task_text(text)
        if self.current:
            raise ValueError("invalid or replayed utterance")
        utterance = self._utterance(stamp, frame)
        origin = utterance["end"]
        key = f"duplex-{self.epoch}-{origin}"
        first = self.latest == -1
        self.latest = frame
        self._prepared = None
        turn = self.current = Turn(self.epoch, origin, key)
        payload = {
            "text": value, "surface": "voice-live",
            "native_duplex": {"language": self.language, "first": first, "utterance": utterance},
        }
        self._check_live(turn)
        receipt = await self.owner.submit(
            self.actor, Submission(key, self.ref, payload, "queue"),
            _authorize_write=lambda _conn: self._check_live(turn),
        )
        self._check_live(turn)
        if receipt.ref != self.ref or receipt.authority_epoch != self.term:
            self.invalidate()
            raise PermissionError("foreign admission")
        self.current = replace(turn, admission=receipt.admission_id)
        return self.current

    async def wait(self, turn):
        """Subscribe before yielding so a concurrent publication cannot be lost."""
        self._check_live(turn)
        owner, key = self.owner, turn.admission
        waiter = owner.waiters.get(key)
        created = waiter is None
        if created:
            waiter = owner.waiters[key] = asyncio.get_running_loop().create_future()
        observing = False
        try:
            receipt = await asyncio.to_thread(owner.published_receipt, self.actor, self.ref, key)
            observing = receipt.status in ("queued", "started")
        finally:
            if not observing and created and owner.waiters.get(key) is waiter:
                owner.waiters.pop(key)
        if observing:
            # The observer can stop while the owner's delivery remains live.
            await asyncio.shield(waiter)
        self._check_live(turn)

    async def answer_current(self, turn):
        """Keep the execution fence while an earlier acknowledgement drains."""
        prepared = self._prepared
        if not prepared or turn is not prepared[0] or self.epoch != turn.epoch or not self.active():
            return False
        self.verify()
        handle = await self.owner.resolve(self.actor, self.ref)
        return (self._prepared is prepared and handle.execution_generation == prepared[1]
                and self.epoch == turn.epoch and self.active())

    async def release_answer(self, turn) -> ReleasedAnswer | None:
        """Consume the exact prepared result only at the start of its generation."""
        current = await self.answer_current(turn)
        if self._prepared and self._prepared[0] is turn:
            answer = self._prepared[2]
            self._prepared = None
            if current:
                return answer
        return None

    async def answer(self, turn):
        """Read the authoritative result and current generation at playback time."""
        if turn is not self.current or not turn or not turn.admission:
            return None
        self._check_live(turn)
        owner = self.owner
        receipt = await asyncio.to_thread(owner.published_receipt, self.actor, self.ref, turn.admission)
        self._check_live(turn)
        if (receipt.status != "terminal" or receipt.outcome != "completed"
                or receipt.ref != self.ref or receipt.authority_epoch != self.term
                or type(receipt.execution_generation) is not int):
            self.invalidate()
            return None
        row = await asyncio.to_thread(get_session_admission, owner.db, admission_id=turn.admission)
        handle = await owner.resolve(self.actor, self.ref)
        self._check_live(turn)
        self.invalidate()
        if (not row or row["principal_id"] != self.actor.subject
                or row["target_session_id"] != self.ref.session_id
                or row["request_id"] != turn.request or row["admission_id"] != turn.admission
                or row["owner_epoch"] != self.term or row["status"] != "terminal"
                or row["outcome"] != "completed" or row["generation"] != receipt.execution_generation
                or handle.execution_generation != receipt.execution_generation):
            return None
        saved = await asyncio.to_thread(admission_result, owner.db, turn.admission)
        if self.epoch != turn.epoch or not self.active() or self.current is not None:
            return None
        self.verify()
        result = (saved or {}).get("result") or {}
        if (result.get("failed") or result.get("error") or result.get("interrupted")
                or result.get("completed") is False):
            return None
        try:
            words = trusted_text(result.get("final_response"))
            presentation = ReleasedAnswer.from_turn(result.get("persisted_turn"))
            self._prepared = (turn, receipt.execution_generation, presentation)
            return words
        except ValueError:
            # Full content remains accessible in Chat. Never crop an answer.
            return None
