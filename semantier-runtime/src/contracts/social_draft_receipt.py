"""Pure receipt transition for the existing scoped Core Work execution owner.

Inputs are supplied by the authenticated native Browser/business adapter. A
witness is a pin of independently inspected source/preview or cold readback.
No external effect, additional storage, or publication command exists here.
"""
import hashlib
import json
import re
import unicodedata

_SHA = re.compile(r"^sha256:[a-f0-9]{64}$")
_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,200}$")

def _hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()

def _digest(value):
    return isinstance(value,str) and _SHA.fullmatch(value) is not None

def exact_pin(value,session_ref):
    """Durable scope. Volatile renderer epoch is checked separately by its owner."""
    if not isinstance(value,dict) or set(value)!={"accountName","artifactSha256","byteLength","taskRevision","selection"}:
        raise ValueError("SOCIAL_DRAFT_PIN_INVALID")
    account=value["accountName"]
    if (not isinstance(account,str) or not 0<len(account)<=128 or account.strip()!=account
        or any(ord(c)<32 or ord(c)==127 for c in account) or not _digest(value["artifactSha256"])
        or type(value["byteLength"]) is not int or not 0<value["byteLength"]<=12*1024*1024
        or type(value["taskRevision"]) is not int or not 0<value["taskRevision"]<2**53
        or not isinstance(session_ref,str) or not _ID.fullmatch(session_ref)):
        raise ValueError("SOCIAL_DRAFT_PIN_INVALID")
    s=value["selection"]
    if not isinstance(s,dict) or set(s)!={"kind","projectId","bindingRevision","scopeEpoch","relativePath","name"}:
        raise ValueError("SOCIAL_DRAFT_PIN_INVALID")
    path=s["relativePath"]
    if (s["kind"]!="file" or not isinstance(s["projectId"],str) or not re.fullmatch(r"p_[a-f0-9]{8}",s["projectId"])
        or type(s["bindingRevision"]) is not int or not 0<s["bindingRevision"]<2**53
        or type(s["scopeEpoch"]) is not int or not 0<=s["scopeEpoch"]<2**53
        or not isinstance(path,str) or not 0<len(path)<=2048 or path.strip()!=path
        or any(c in path for c in ("\\",":")) or any(ord(c)<32 for c in path)
        or any(not part or part.startswith(".") for part in path.split("/"))
        or s["name"]!=path.split("/")[-1] or not path.lower().endswith(".docx")):
        raise ValueError("SOCIAL_DRAFT_PIN_INVALID")
    return {"kind":"social_media_draft.v1","effect":"draft_only","account":account,
            "artifact_sha256":value["artifactSha256"],"byte_length":value["byteLength"],
            "task_revision":value["taskRevision"],"session_ref":session_ref,"project_id":s["projectId"],
            "project_binding_revision":s["bindingRevision"],"relative_path":path}

def receipt_identity(value):
    # Same exact source/account cannot obtain another effect by changing caller
    # request ID, session, project revision, or file path.
    pin=exact_pin(value,"identity")
    return "social-draft-"+_hash([unicodedata.normalize("NFC",pin["account"]),pin["artifact_sha256"]])


def _require_readback(state, target, witness, draft_ref):
    if (state["status"] not in {"SAVE_UNKNOWN", "DRAFT_SAVED_VERIFIED"}
            or witness != state.get("preview_witness") or not _digest(witness)):
        raise ValueError("SOCIAL_DRAFT_READBACK_UNQUALIFIED")
    if not isinstance(draft_ref, str) or not re.fullmatch(r"[0-9]{1,32}", draft_ref):
        raise ValueError("SOCIAL_DRAFT_PLATFORM_ID_REQUIRED")
    if target == state["save_target"]:
        raise ValueError("SOCIAL_DRAFT_INDEPENDENT_OBSERVATION_REQUIRED")


def transition(state,action,target,witness=None,draft_ref=None):
    if action not in {"reserve_import","attest_prefilled","reserve_save","attest_listing","attest_readback"} or not _digest(target):
        raise ValueError("SOCIAL_DRAFT_EFFECT_INVALID")
    def result(value,dispatch=False):
        return value,{"status":value["status"],"dispatch":dispatch,"reconcile_only":not dispatch and value["status"] in {
            "IMPORT_UNKNOWN","SAVE_UNKNOWN","DRAFT_SAVED_VERIFIED"}}
    if state is None:
        if action!="reserve_import":raise ValueError("SOCIAL_DRAFT_NO_IMPORT_RESERVATION")
        return result({"status":"IMPORT_UNKNOWN","import_target":target},True)
    if action=="reserve_import":return result(state)
    if action=="reserve_save":
        if state["status"]!="PREFILLED":return result(state)
        if target!=state["import_target"] or not _digest(witness) or witness!=state["preview_witness"]:
            raise ValueError("SOCIAL_DRAFT_PREVIEW_PIN_MISMATCH")
        return result({**state,"status":"SAVE_UNKNOWN","save_target":target},True)
    if action=="attest_prefilled":
        if target!=state["import_target"] or not _digest(witness):
            raise ValueError("SOCIAL_DRAFT_PREVIEW_PIN_MISMATCH")
        if state["status"]=="IMPORT_UNKNOWN":
            return result({**state,"status":"PREFILLED","preview_witness":witness})
        if state.get("preview_witness")!=witness:raise ValueError("SOCIAL_DRAFT_PREVIEW_PIN_MISMATCH")
        return result(state)
    _require_readback(state, target, witness, draft_ref)
    if action=="attest_listing":
        if state.get("listing_draft_ref") is not None:
            if state["listing_draft_ref"]!=draft_ref:raise ValueError("SOCIAL_DRAFT_LISTING_CONFLICT")
            return result(state)
        if state["status"]!="SAVE_UNKNOWN":raise ValueError("SOCIAL_DRAFT_LISTING_UNQUALIFIED")
        return result({**state,"listing_draft_ref":draft_ref,"listing_target":target})
    if state.get("listing_draft_ref")!=draft_ref or target==state.get("listing_target"):
        raise ValueError("SOCIAL_DRAFT_INDEPENDENT_LIST_AND_COLD_READ_REQUIRED")
    if state["status"]=="DRAFT_SAVED_VERIFIED":
        if state["draft_ref"]!=draft_ref:raise ValueError("SOCIAL_DRAFT_READBACK_CONFLICT")
        return result(state)
    return result({**state,"status":"DRAFT_SAVED_VERIFIED","draft_ref":draft_ref,"readback_target":target})
