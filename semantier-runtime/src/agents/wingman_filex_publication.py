"""Publish the retained result of an explicitly authorized personal Wingman turn."""

import asyncio
from datetime import datetime, timezone
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def render_draft(text):
    """Keep document bytes stable across retries of the same settled reply."""
    from docx import Document

    document = Document()
    document.core_properties.modified = datetime(2000, 1, 1, tzinfo=timezone.utc)
    for line in text.splitlines():
        if line.strip():
            document.add_paragraph(line)
    rendered = BytesIO()
    document.save(rendered)
    canonical = BytesIO()
    with ZipFile(rendered) as source, ZipFile(canonical, "w") as target:
        for name in sorted(source.namelist()):
            target.writestr(ZipInfo(name), source.read(name), compress_type=ZIP_DEFLATED)
    return canonical.getvalue()


async def submit_and_publish(context, selected, session_id, payload, filex, filehelper=None):
    from agents.wingman_chat_context import submit_scoped_wingman_chat
    from gateway.session_results import admission_result

    result = await submit_scoped_wingman_chat(context, selected, session_id, payload)
    receipt = result["receipt"]
    if receipt["status"] != "terminal" or receipt["outcome"] != "completed":
        return result

    def commit():
        saved = admission_result(selected, receipt["admission_id"])
        text = (saved or {}).get("result", {}).get("final_response")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Completed Wingman draft has no retained text")
        name = f"winman-draft-{receipt['admission_id']}.docx"
        return filex.commit_generated_file(context, name, render_draft(text))

    document = await asyncio.to_thread(commit)
    result["filex_document"] = document
    if filehelper is not None:
        from agents.weixin_filehelper_hosted import admit_published_file

        result["filehelper_delivery"] = await asyncio.to_thread(
            admit_published_file, context, filehelper, receipt["admission_id"], document,
        )
    return result
