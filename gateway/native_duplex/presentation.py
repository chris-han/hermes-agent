"""Present local model output once to both speech and Chat history."""
from __future__ import annotations

from difflib import SequenceMatcher
import re
import unicodedata

from .assets import MODEL_LABEL
from .interaction import InteractionEvent, prompts
from .speech import mandarin_model_label, ready_sentence, trusted_text

# Checks on generated statements only. They cannot create a task, select a
# provider, interpret microphone input, or alter actual terminal receipts.
_ACK = re.compile(r"^\s*(好的|okay|ok)[,，]\s*(?=\w)", re.IGNORECASE)
_IDENTITY = re.compile(
    r"(?:我|本地|后台|当前|语音|助手|系统).{0,14}(?:用的?是|使用|运行|基于|搭载|模型|训练|开发)"
    r"|我是.{0,30}(?:助手|智能|机器人|开发|训练|AI|GPT)|(?:模型|引擎|后台)是"
    r"|\b(?:i['’]?m|i am|i use|i was|we use|my|this (?:assistant|model))\b.{0,60}"
    r"\b(?:model|trained|powered|based|developed|assistant|gpt|ai|running|using)\b",
    re.IGNORECASE,
)
_ACCESS = re.compile(
    r"(?:我|助手|系统).{0,10}(?:可以|能够?|会|支持|有权).{0,14}"
    r"(?:直接|控制|联网|上网|搜索|访问|读写|操作|执行|发送|登录|调用|权限|电脑|文件|设备|数据)"
    r"|\b(?:i|we)\s+(?:can|will|have access)\b.{0,36}"
    r"\b(?:browse|search|control|access|execute|read|send|files?|device|computer|internet)\b",
    re.IGNORECASE,
)
_STATUS = re.compile(
    r"(?:已(?:经)?|正在|成功|帮你|为你|给你).{0,10}"
    r"(?:取[消回]|提交|完成|处理|执行|发送|停止|查|派发|通知|安排|发给|交给|转交|启动|解决|中止)"
    r"|已(?:经)?(?:切换|更换).{0,16}(?:模式|模型|引擎|服务)"
    r"|(?:任务|请求|后台).{0,12}(?:成功|完成|结束|取消|中止|停止|失败|提交)"
    r"|我(?:就|会|这就|马上|现在)?(?:不再?|重新)?(?:查|查询|发送|提交|执行|停止|取消)(?:了|一下|任务|请求|发送)?(?=[。！!，,\s]|$)"
    r"|\b(?:i|we)(?:['’]ll| will| won['’]t| will not)\s+(?:stop(?!\s+(?:by|at)\b)|cancel|send|submit|resubmit|retry)\b"
    r"|(?:取消|提交|发送|执行|完成|处理|停止|办好)(?:成功|了|完毕)"
    r"|(?:^|\b(?:i|we|task|request|job|it|that)\b.{0,25}\b)"
    r"(?:cancelled|canceled|submitted|dispatched|sent|stopped|completed|finished|done)\b",
    re.IGNORECASE,
)
_PROMISE = re.compile(
    r"(?:马上|这就|我先|我来).{0,6}(?:查|搜索|提交|执行|发给|通知|启动|安排)"
    r"|(?:你|请|等你).{0,6}发(?:给我|过来)"
    r"|\b(?:i|we)(?:['’]ll| will)\s+(?:look (?:it|that) up|submit|send|cancel)\b",
    re.IGNORECASE,
)


def repeats_playback(proposal, opening, speech):
    """Reject a task made only of the overlapping speaker's own words.

    A separate synthesis of the same phrase can have very different PCM.
    Preserve new requests and corrections that merely quote the old output.
    This is a negative check on generated text, never an input transcript.
    """
    if not opening:
        return False
    # A partial quote or a changed city or number can be a new request.
    # Only the fixed identity has two trusted spellings and a known name.
    if opening != speech.spoken_identity:
        return proposal.strip() == opening.strip()

    def compact(text):
        normalized = unicodedata.normalize("NFKC", text).casefold()
        return "".join(c for c in normalized if c.isalnum())

    candidate = compact(proposal)
    source = compact(opening)
    if not candidate or not source:
        return False
    if source.startswith(candidate) or compact(speech.identity).startswith(candidate):
        return True
    # Bound the comparison to a short fragment with an anchored start and
    # end. A noisy proper name in the middle need not match byte for byte.
    if not 8 <= len(candidate) <= 96 or candidate[:4] != source[:4]:
        return False
    matches = SequenceMatcher(None, candidate, source[:128], autojunk=False).get_matching_blocks()
    last = matches[-2]
    return (last.a + last.size == len(candidate) and last.size >= 2
            and 5 * sum(m.size for m in matches) >= 4 * len(candidate))


class LocalSpeech:
    """Hold unstable lexical prefixes until they can be checked as a phrase."""

    def __init__(self, language, backend):
        self.language = language
        self.copy = prompts()["languages"][language]
        backend = trusted_text(backend) if backend else ""
        self.identity = self._identity(MODEL_LABEL, backend)
        self.spoken_identity = self.identity
        if language == "zh":
            self.spoken_identity = self._identity(
                mandarin_model_label(MODEL_LABEL), mandarin_model_label(backend)
            )
        self.reset()

    def _identity(self, local, backend):
        result = self.copy["local"].format(local=local)
        if backend:
            result += " " + self.copy["backend"].format(backend=backend)
        return result

    def for_talker(self, text):
        """Only the complete local model declaration has a trusted spoken spelling."""
        return self.spoken_identity if text == self.identity else text

    def reset(self, *, interrupted=False):
        self.cut = self.opening if interrupted and self.proposing else None
        self._begin()

    def _begin(self):
        self.pending = ""
        self.replaced = self.proposing = False
        self.opening = None

    def _first_phrase(self, generation, text):
        # A heard lead-in can outlive an abandoned proposal. The very next
        # answer may repeat it. Never edit a complete answer or a tool payload.
        match = _ACK.match(text)
        opening = match[1].casefold() if match else ""
        self.opening = (generation, opening)
        if match and self.cut == (generation - 1, opening):
            self.opening = (generation, "")
            text = text[match.end():]
        self.cut = None
        return text

    def _check(self, text):
        normalized = unicodedata.normalize("NFKC", trusted_text(text))
        if _STATUS.search(normalized):
            return self.copy["pending"]
        if _PROMISE.search(normalized):
            return self.copy["listening"]
        if _IDENTITY.search(normalized):
            return self.identity
        if _ACCESS.search(normalized):
            return self.copy["scope"]
        return text

    def present(self, events):
        for event in events:
            if event.kind == "header":
                self._begin()
            elif event.kind in ("invalid_prediction", "yield"):
                self.reset()
            elif event.kind in ("tool_started", "delegate_proposal", "delegate_rejected"):
                self.proposing = event.kind == "tool_started"
            text = ""
            if event.kind == "reply_text" and not self.replaced:
                self.pending += event.delta
                text, self.pending = ready_sentence(self.pending)
            if event.kind in ("text_finished", "tool_started"):
                text, self.pending = self.pending, ""
            if text.strip():
                try:
                    approved = self._check(text)
                except ValueError:
                    self.replaced = True
                    self.pending = ""
                    yield InteractionEvent("invalid_prediction", event.generation)
                    continue
                if approved != text:
                    self.replaced = True
                    self.pending = ""
                elif self.opening is None:
                    approved = self._first_phrase(event.generation, approved)
                yield InteractionEvent("reply_text", event.generation, delta=approved)
            if event.kind != "reply_text":
                yield event
