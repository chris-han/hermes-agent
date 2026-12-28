"""Link one completed microphone utterance to the normal Chat admission and settlement."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, replace

from gateway.config import Platform
from gateway.session_contract import Submission
from gateway.session_results import admission_result
from hermes_state_runtime import get_session_admission

from .history import DialogueHistory
from .speech import trusted_text


@dataclass(frozen=True, slots=True)
class Turn:
    epoch: str
    origin: int
    request: str
    admission: str = ""


class Chat:
    """Bound by the same authenticated native transport as the attached Desktop."""

    def __init__(self, connection, ref, *, active=lambda: True):
        self.connection = connection
        self.owner = connection.authority
        self.actor, self.ref = connection.actor, ref
        self.instance, self.term = self.owner.instance_id, self.owner.epoch
        self.active = active
        self.epoch = self.language = self.current = None
        self.latest = -1
        self.dialogue_history = DialogueHistory(self)

    async def stage_dialogue(self, origin, *, user=None, assistant=None, close=False):
        return await asyncio.to_thread(self.dialogue_history.stage, origin, user, assistant, close)

    async def project_dialogue(self):
        return await asyncio.to_thread(self.dialogue_history.project)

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

    def history(self):
        from gateway.session_local_recovery import local_history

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
            recent.append({"role": role, "text": words})
        # A local pair can be staged while the same session's canonical task
        # writer is busy; never make the native model forget it on reconnect.
        for _, pending in self.dialogue_history.pending():
            for role in ("user", "assistant"):
                if pending.get(role):
                    recent.append({"role": role, "text": pending[role]})
        return json.dumps(recent[-12:], ensure_ascii=False, separators=(",", ":")) if recent else ""

    def start(self, epoch, language):
        self.verify()
        if self.epoch or not epoch or language not in ("zh", "en"):
            raise ValueError("invalid voice activation")
        self.epoch, self.language, self.latest = epoch, language, -1

    def invalidate(self):
        # Withdrawing a presentation never undoes a committed Chat operation.
        self.current = None

    def end(self):
        self.invalidate()
        self.epoch = self.language = None

    def _check_live(self, turn):
        if (turn is not self.current or self.epoch != turn.epoch or not self.active()
                or self.owner.retired or self.owner.epoch != self.term):
            raise PermissionError("voice lease retired")
        # The Desktop may have detached while waiting for the session writer.
        self.verify()

    async def submit(self, stamp, text):
        """Only the server's closed evidence can call this, never a socket payload."""
        self.verify()
        start, last, origin = stamp
        value = trusted_text(text)
        if (not self.epoch or self.current or value.startswith(("/", "／"))
                or not all(type(i) is int for i in stamp)
                or not self.latest < start <= last or origin - last != 13):
            raise ValueError("invalid or replayed utterance")
        key = f"duplex-{self.epoch}-{origin}"
        first = self.latest == -1
        self.latest = origin
        turn = self.current = Turn(self.epoch, origin, key)
        payload = {
            "text": value, "surface": "voice-live",
            "native_duplex": {"language": self.language, "first": first},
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
        """Wait for settlement without consuming an answer while the microphone is busy."""
        self._check_live(turn)
        owner = self.owner
        receipt = await owner.receipt(self.actor, self.ref, turn.admission)
        if receipt.status in ("queued", "started"):
            # Share the canonical delivery waiter; a stopped microphone must
            # not cancel settlement, suppress the Chat result or retry a task.
            waiter = owner.waiters.get(turn.admission)
            if waiter is None:
                waiter = owner.waiters[turn.admission] = asyncio.get_running_loop().create_future()
            await asyncio.shield(waiter)
            self._check_live(turn)

    async def answer(self, turn):
        """Read the authoritative result and current generation at playback time."""
        if turn is not self.current or not turn or not turn.admission:
            return None
        self._check_live(turn)
        owner = self.owner
        receipt = await owner.receipt(self.actor, self.ref, turn.admission)
        self._check_live(turn)
        if (receipt.status != "terminal" or receipt.outcome != "completed"
                or receipt.ref != self.ref or receipt.authority_epoch != self.term
                or type(receipt.execution_generation) is not int):
            self.invalidate()
            return None
        row = get_session_admission(owner.db, admission_id=turn.admission)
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
        saved = admission_result(owner.db, turn.admission)
        result = (saved or {}).get("result") or {}
        if (result.get("failed") or result.get("error") or result.get("interrupted")
                or result.get("completed") is False):
            return None
        try:
            return trusted_text(result.get("final_response"))
        except ValueError:
            # Full content remains accessible in Chat. Never crop an answer.
            return None
