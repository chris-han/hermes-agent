#!/usr/bin/env python3
"""Interact with the in-app browser / preview pane in the Hermes desktop GUI (click, type, scroll).

Elements are addressed by legible refs from ``action="elements"`` (``btn-sign-in``); a ref survives
re-renders and only a navigation retires it, so the renderer answers with a *delta* instead of
re-sending the inventory. Round-trips through the gateway's blocking-prompt bridge
(``preview.act.request`` / ``preview.act.respond``); this module is schema + a thin dispatcher over
the platform-injected callback. ``desktop_ui`` toolset: desktop-sourced sessions only.
"""

from typing import Callable, Optional
import re

from tools.desktop_ui import passthrough_json
from tools.registry import registry, tool_error

ACTIONS = ("elements", "click", "hover", "type", "scroll", "press", "strobe", "back", "forward", "reload", "pin_word", "import_word", "verify_word_preview", "save_word_draft", "observe_word_draft_listing", "verify_word_draft_readback", "open_word_draft_listing", "open_verified_word_draft")
SCROLL_TO = ("top", "bottom")

# Verbs that need something to act on — a ref from the last inventory, or a
# raw CSS selector. `scroll` is deliberately absent: bare, it scrolls the page.
NEEDS_TARGET = ("click", "hover", "type", "press")


def valid_word_input(value):
    """An exact locator and byte pin, not an authority or raw native path."""
    keys={"accountName","artifactSha256","byteLength","taskRevision","selection"}
    if not isinstance(value,dict) or set(value)!=keys:
        return False
    account,sha,size,task,selection=(value[k] for k in ("accountName","artifactSha256","byteLength","taskRevision","selection"))
    def integer(v,lower,upper=2**53-1):
        return type(v) is int and lower<=v<=upper
    if (not isinstance(account,str) or not 0<len(account)<=128 or account.strip()!=account
        or any(ord(c)<32 or ord(c)==127 for c in account) or not isinstance(sha,str)
        or not re.fullmatch(r"sha256:[a-f0-9]{64}",sha) or not integer(size,1,12*1024*1024)
        or not integer(task,1)):
        return False
    if not isinstance(selection,dict) or set(selection)!={"kind","projectId","bindingRevision","scopeEpoch","relativePath","name"}:
        return False
    path=selection["relativePath"]
    return (selection["kind"]=="file" and isinstance(selection["projectId"],str)
        and bool(re.fullmatch(r"p_[a-f0-9]{8}",selection["projectId"]))
        and integer(selection["bindingRevision"],1) and integer(selection["scopeEpoch"],0)
        and isinstance(path,str) and 0<len(path)<=2048 and path.strip()==path
        and not any(c in path for c in ("\\",":")) and not any(ord(c)<32 for c in path)
        and all(part and not part.startswith(".") for part in path.split("/"))
        and selection["name"]==path.split("/")[-1] and path.lower().endswith(".docx"))


def valid_word_source(value):
    if not isinstance(value,dict) or set(value)!={"accountName","artifactSha256","byteLength","relativePath"} or not isinstance(value["relativePath"],str):
        return False
    return valid_word_input({"accountName":value["accountName"],"artifactSha256":value["artifactSha256"],
        "byteLength":value["byteLength"],"taskRevision":1,"selection":{"kind":"file","projectId":"p_00000000",
        "bindingRevision":1,"scopeEpoch":0,"relativePath":value["relativePath"],"name":value["relativePath"].split("/")[-1]}})


def drive_preview_tool(
    action: str = "", ref: Optional[str] = None, selector: Optional[str] = None, text: Optional[str] = None,
    key: Optional[str] = None, submit: Optional[bool] = None, amount: Optional[int] = None,
    to: Optional[str] = None, limit: Optional[int] = None, full: Optional[bool] = None,
    allow_shortcut: Optional[bool] = None, word_input: Optional[dict] = None, word_source: Optional[dict] = None,
    callback: Optional[Callable] = None) -> str:
    """Dispatch one interaction to the desktop renderer and return its outcome."""
    if callback is None:
        return tool_error("drive_preview is only available in the Hermes desktop app.")
    verb = (action or "").strip().lower()
    if verb not in ACTIONS:
        return tool_error(f"action must be one of: {', '.join(ACTIONS)}.")
    if verb in ("import_word", "verify_word_preview", "save_word_draft", "observe_word_draft_listing", "verify_word_draft_readback", "open_word_draft_listing", "open_verified_word_draft"):
        if not valid_word_input(word_input) or any(v is not None for v in (ref,selector,text,key,submit,amount,to,limit,full,allow_shortcut,word_source)):
            return tool_error("Native Word draft action requires only the exact signed project Word input pin; no host path, selectors, or submit.")
    elif verb=="pin_word":
        if not valid_word_source(word_source) or any(v is not None for v in (ref,selector,text,key,submit,amount,to,limit,full,allow_shortcut,word_input)):
            return tool_error("pin_word requires only the user-confirmed relative project file and exact hash/size; no native path or upload.")
    elif word_input is not None or word_source is not None:
        return tool_error("Word pins are only valid for the corresponding Word action.")
    if verb in NEEDS_TARGET and not (ref or selector):
        return tool_error(f"{verb} needs a ref from action='elements' (e.g. 'btn-sign-in') or a CSS selector.")
    if verb == "type" and text is None:
        return tool_error("type needs the text to enter.")
    if verb == "press" and not key:
        return tool_error("press needs a key, e.g. 'Enter' or 'Escape'.")
    if to is not None and to not in SCROLL_TO:
        return tool_error(f"to must be one of: {', '.join(SCROLL_TO)}.")
    try:
        fields = (
            ("action", verb), ("ref", ref), ("selector", selector), ("text", text), ("key", key),
            ("submit", submit), ("full", full), ("to", to), ("allow_shortcut", allow_shortcut),
            ("amount", None if amount is None else int(amount)), ("max", None if limit is None else int(limit)), ("word_input",word_input),("word_source",word_source),
        )
    except (TypeError, ValueError):
        return tool_error("amount and max must be integers.")
    try:
        raw = callback({name: val for name, val in fields if val is not None})
    except Exception as exc:
        return tool_error(f"Failed to act on the in-app browser: {exc}")
    if not raw:
        return tool_error(
            "No GUI window answered with a page: no preview tab is open. "
            "Open a page with open_preview first. If the pane IS open, the desktop app "
            "may be older than this backend — its bridge-unavailable error names that case.")
    return passthrough_json(raw)


ACT_PREVIEW_SCHEMA = {
    "name": "drive_preview",
    # Response-shape teaching kept only where skipping it wastes calls (delta
    # semantics, rebound refs, strobe's burst): a model that doesn't know them
    # re-reads pages or loops strobe.
    # See #95681.
    "description": (
        "Use the web page open in the desktop preview pane (the one "
        "`desktop_preview` opens): log in, fill forms, click through flows. ALWAYS "
        "start with action='elements' — it inventories clickable/typable "
        "things as refs ('btn-sign-in') with role/label/value; act by ref, "
        "not guessed selectors. Refs survive re-renders and only die on "
        "navigation (you'll be told they're stale — call elements again). "
        "After the first full inventory, actions answer with a DELTA: "
        "'added' in full, 'changed' as ref + moved fields, 'removed'/"
        "'rebound' as ref lists ('rebound' needs nothing from you — the ref "
        "already follows the rebuilt element). Anything unmentioned is "
        "unchanged; do not re-read to check. Input is real (pointer travels, "
        "hover menus open). Actions: elements, click, hover (park the "
        "pointer — opens dropdowns before clicking in), type (submit=true "
        "also presses Enter), scroll, press, strobe (visual flourish only — "
        "one call runs a multi-second burst; never loop it), back/forward/"
        "reload. Moves draw live and fade; annotate_preview leaves a lasting "
        "mark. A printable press on body/html is refused unless allow_shortcut "
        "is true. Page text only: desktop_preview action=read. Separate automated "
        "browser: browser_* tools. pin_word resolves the current signed project/task and verified document bytes without upload. "
        "import_word uses only an exact signed project/task Word file "
        "pin with the existing visible native WeChat new-draft import dialog. No file path or save/publish. "
        "verify_word_preview compares source and actual editor and records the exact receipt; save_word_draft saves one verified draft only; observe_word_draft_listing requires unique matching native draft identity; verify_word_draft_readback independently compares the reopened native draft with source. open_word_draft_listing follows only an actually visible exact draft-list link, and open_verified_word_draft follows only the uniquely observed authorized draft from its independent listing. A delivered input or attempted save is not a saved draft; unknown outcomes require read-only reconciliation."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(ACTIONS),
                "description": "Start with 'elements'.",
            },
            "ref": {
                "type": "string",
                "description": "Element ref from an earlier elements call.",
                "pattern": r"\S",
            },
            "selector": {
                "type": "string",
                "description": "CSS selector fallback. Prefer ref.",
                "pattern": r"\S",
            },
            "text": {"type": "string", "description": "type: the text."},
            "submit": {
                "type": "boolean",
                "description": "type: press Enter + submit the form after.",
            },
            "key": {
                "type": "string",
                "description": "press: key name ('Enter', 'Escape', 'ArrowDown').",
            },
            "allow_shortcut": {
                "type": "boolean",
                "description": "press: allow a printable key on body/html. Off by default.",
            },
            "amount": {
                "type": "integer",
                "description": "scroll: pixels (negative = up; default ~one screen).",
            },
            "to": {
                "type": "string",
                "enum": list(SCROLL_TO),
                "description": "scroll: jump to top/bottom instead.",
            },
            "max": {
                "type": "integer",
                "description": "elements: cap the inventory.",
            },
            "word_source": {
                "type":"object","additionalProperties":False,
                "required":["accountName","artifactSha256","byteLength","relativePath"],
                "properties":{"accountName":{"type":"string"},"artifactSha256":{"type":"string"},
                  "byteLength":{"type":"integer","minimum":1,"maximum":12*1024*1024},"relativePath":{"type":"string"}},
                "description":"Read-only current signed project file pin, exact approved bytes; no host absolute path."
            },
            "word_input": {
                "type":"object", "additionalProperties":False,
                "required":["accountName","artifactSha256","byteLength","taskRevision","selection"],
                "properties":{
                    "accountName":{"type":"string"},
                    "artifactSha256":{"type":"string","pattern":"^sha256:[a-f0-9]{64}$"},
                    "byteLength":{"type":"integer","minimum":1,"maximum":12*1024*1024},
                    "taskRevision":{"type":"integer","minimum":1},
                    "selection":{"type":"object","additionalProperties":False,
                        "required":["kind","projectId","bindingRevision","scopeEpoch","relativePath","name"],
                        "properties":{"kind":{"const":"file"},"projectId":{"type":"string"},
                            "bindingRevision":{"type":"integer","minimum":1},"scopeEpoch":{"type":"integer","minimum":0},
                            "relativePath":{"type":"string"},"name":{"type":"string"}}}
                },
                "description":"Current selected project file identity and exact caller-approved revision/hash/bytes; the renderer independently resolves and verifies it."
            },
            "full": {
                "type": "boolean",
                "description": "elements: full re-read instead of a delta. Rarely needed.",
            },
        },
        "required": ["action"],
        "allOf": [
            {"if": {"properties": {"action": {"enum": ["click", "hover", "type"]}}, "required": ["action"]},
             "then": {"anyOf": [{"required": ["ref"]}, {"required": ["selector"]}]}},
            {"if": {"properties": {"action": {"const": "type"}}, "required": ["action"]}, "then": {"required": ["text"]}},
            {"if": {"properties": {"action": {"const": "press"}}, "required": ["action"]}, "then": {"required": ["key"]}},
            {"if": {"properties": {"action": {"enum": ["import_word", "verify_word_preview", "save_word_draft", "observe_word_draft_listing", "verify_word_draft_readback", "open_word_draft_listing", "open_verified_word_draft"]}}, "required": ["action"]}, "then": {"required": ["word_input"]}},
            {"if": {"properties": {"action": {"const": "pin_word"}}, "required": ["action"]}, "then": {"required": ["word_source"]}},
        ],
    },
}


registry.register(
    name="drive_preview",
    toolset="desktop_ui",
    schema=ACT_PREVIEW_SCHEMA,
    handler=lambda args, **kw: drive_preview_tool(
        action=args.get("action", ""), limit=args.get("max"), callback=kw.get("callback"),
        **{k: args.get(k) for k in (
            "ref", "selector", "text", "key", "submit", "amount", "to", "full", "allow_shortcut", "word_input", "word_source")},
    ),
    emoji="🖱️")
