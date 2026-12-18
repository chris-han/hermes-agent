"""Read optional Workbench questions without adding them to conversation text."""
import hashlib
import json
import re


_START = '\n<workbench-suggestions>'
_END = '</workbench-suggestions>'
_NUMBERED_LINE = re.compile(r'([0-9]+)[.)] (.+)')


def _terminal_numbered_questions(response):
    # Some models put the follow-ups in the visible answer. Only project an
    # questions from an exact final numbered list, leaving the answer intact.
    entries = []
    for line in reversed(response.rstrip().splitlines()):
        line = line.strip()
        if not line:
            continue
        match = _NUMBERED_LINE.fullmatch(line)
        if not match:
            break
        number, text = match.groups()
        if text.startswith('**') and text.endswith('**'):
            text = text[2:-2]
        entries.append((number, text))
        if len(entries) > 3:
            return []
    entries.reverse()
    if [number for number, _ in entries] != [str(i) for i in range(1, len(entries) + 1)]:
        return []
    if not entries or not entries[-1][1].endswith(('?', '？')):
        return []
    return [text for _, text in entries if len(text) > 1 and text.endswith(('?', '？'))]


def split_answer(response, request_id):
    answer, marker, trailer = response.partition(_START)
    if not marker:
        candidates = _terminal_numbered_questions(answer)
    else:
        if not answer.strip():
            raise ValueError('Workbench model response has no answer')
        candidate_json = trailer.strip()
        if not candidate_json.endswith(_END) or len(candidate_json) > 4096:
            return answer, []
        try:
            candidates = json.loads(candidate_json[:-len(_END)])
        except (ValueError, RecursionError):
            return answer, []
    if not isinstance(candidates, list) or len(candidates) > 3:
        return answer, []
    questions = []
    seen = set()
    for text in candidates:
        if (not isinstance(text, str) or not 1 <= len(text) <= 400 or text != text.strip()
                or text.startswith('/') or '\n' in text or text.casefold() in seen):
            continue
        seen.add(text.casefold())
        identity = hashlib.sha256(f'{request_id}\0{text}'.encode('utf-8')).hexdigest()
        questions.append({'id': identity, 'text': text})
    return answer, questions


class AnswerStream:
    """Pass answer deltas through while withholding a possible trailer marker."""

    def __init__(self, emit):
        self.emit = emit
        self.pending = ''
        self.in_trailer = False

    def push(self, delta):
        if self.in_trailer:
            return
        combined = self.pending + delta
        marker = combined.find(_START)
        if marker >= 0:
            self.pending = ''
            self.in_trailer = True
            if marker:
                self.emit(combined[:marker])
            return
        retained = min(len(combined), len(_START) - 1)
        while retained and not _START.startswith(combined[-retained:]):
            retained -= 1
        boundary = len(combined) - retained
        if boundary:
            self.emit(combined[:boundary])
        self.pending = combined[boundary:]

    def finish(self):
        if self.pending:
            self.emit(self.pending)
            self.pending = ''
