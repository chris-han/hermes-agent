"""Replay Zhejiang provincial procurement notice payloads and the paired change table."""
from datetime import datetime
from html import unescape
import json
import re
from urllib.parse import unquote
from zoneinfo import ZoneInfo

from semantier.knowledge_feature_packs.canonical_source_ir_adapter import adapt_docx_bytes

HOST = "zfcg.czt.zj.gov.cn"
DETAIL = f"https://{HOST}/portal/detail?articleId="
DOMAIN = "https://zcy-gov-open-doc.oss-cn-north-2-gov-1.aliyuncs.com/"


def article_id(uri):
    if not uri.startswith(DETAIL) or not re.fullmatch(
        r"(?:[a-zA-Z0-9]|%2B|%2F){22}%3D%3D", uri[len(DETAIL):]
    ):
        raise ValueError("OFFICIAL_TENDER_SOURCE_URL_INVALID")
    return unquote(uri[len(DETAIL):])


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("OFFICIAL_TENDER_DUPLICATE_FIELD")
    return data


def _field_day(text, name):
    values = re.findall(name + r"\s*[:：]\s*(\d{4})年(\d{2})月(\d{2})日", text)
    if len(values) != 1:
        raise ValueError("OFFICIAL_TENDER_DATE_REQUIRED")
    return "-".join(values[0])


def notice(uri, attachment, raw, *, amendment):
    try:
        payload = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique)
        data = payload["result"]["data"]
        link = data["attachmentVO"]
        project = data["projectCode"]
        text = unescape(re.sub("<[^>]+>", "", data["content"]))
        projects = re.findall(r"项目编号\s*[:：]\s*([A-Za-z0-9_.-]+)", text)
        if (payload["success"] is not True or payload.get("error") or data["siteId"] != 110
                or data["articleId"] != article_id(uri) or data["announcementType"] != (3005 if amendment else 3001)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{5,119}", project)
                or set(projects) != {project} or not data["projectName"].strip()
                or link["domain"] != DOMAIN or type(data["publishDate"]) is not int
                or sum(DOMAIN + item["fileId"] == attachment and item["isShow"] is True
                       for item in link["attachments"]) != 1):
            raise ValueError
        day = datetime.fromtimestamp(data["publishDate"] / 1000, ZoneInfo("Asia/Shanghai")).date().isoformat()
        if amendment and _field_day(text, "更正日期") != day:
            raise ValueError
        original = _field_day(text, "首次公告日期") if amendment else day
        return project, data["projectName"], original, day
    except (TypeError, KeyError, ValueError, AttributeError, OverflowError, OSError) as exc:
        raise ValueError("OFFICIAL_TENDER_PROVINCIAL_NOTICE_MISMATCH") from exc


def verify_pair(urls, sources, previous, proposed):
    original = notice(*urls[:2], sources[0], amendment=False)
    changed = notice(*urls[2:], sources[2], amendment=True)
    if original[:3] != changed[:3] or original[3] > changed[3]:
        raise ValueError("OFFICIAL_TENDER_NOTICE_PROJECT_MISMATCH")
    document = adapt_docx_bytes(sources[3], source_identity_ref="source:amendment-appendix")
    cells = {}
    for block in document.blocks:
        if block.block_type == "cell":
            key = tuple(block.structure[k] for k in ("tableOrdinal", "rowOrdinal", "columnOrdinal"))
            if key in cells:
                raise ValueError("OFFICIAL_TENDER_DUPLICATE_CELL")
            cells[key] = block.content.rstrip("\n")
    rows = [(table, row, col) for (table, row, col), value in cells.items() if value == previous]
    if len(rows) == 1 and list(cells.values()).count(proposed) == 1:
        table, row, col = rows[0]
        if (row > 1 and cells.get((table, 1, col)) == "更正前内容"
                and cells.get((table, 1, col+1)) == "更正后内容"
                and cells.get((table, row, col+1)) == proposed):
            return changed[0], changed[3]
    raise ValueError("OFFICIAL_TENDER_ATTACHMENT_OCCURRENCE_MISMATCH")
