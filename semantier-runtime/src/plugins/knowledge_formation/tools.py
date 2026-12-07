from __future__ import annotations

import json
import logging
import re

from pydantic import ValidationError

from agents.knowledge_formation_tool_api import authenticated_tool_api
from agents.workspace_uploads import WorkspaceUploadError

logger = logging.getLogger(__name__)


def _invoke(operation, args):
    try:
        result = authenticated_tool_api().invoke(operation=operation, payload=args)
        return json.dumps({"ok": True, "result": result}, ensure_ascii=False)
    except ValidationError:
        code = "INVALID_REQUEST"
    except KeyError:
        code = "KNOWLEDGE_CANDIDATE_NOT_FOUND"
    except PermissionError:
        code = "FORBIDDEN"
    except WorkspaceUploadError as exc:
        code = "UPLOAD_UNAVAILABLE" if exc.code == "NOT_FOUND" else "UPLOAD_REJECTED"
    except ValueError as exc:
        candidate = str(exc).split(":", 1)[0]
        code = candidate if re.fullmatch(r"[A-Z][A-Z0-9_]{1,100}", candidate) else "REQUEST_REJECTED"
    except Exception as exc:
        logger.error("Knowledge formation tool failed: operation=%s exception_type=%s", operation, type(exc).__name__)
        code = "INTERNAL_ERROR"
    return json.dumps({"ok": False, "error": {"code": code}}, ensure_ascii=False)


def form_knowledge_candidate(args, **_kwargs):
    return _invoke("form", args)


def read_knowledge_candidate(args, **_kwargs):
    return _invoke("read", args)


def persist_formed_knowledge_candidate(args, **_kwargs):
    return _invoke("persist_formed", args)
