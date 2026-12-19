from pathlib import Path
import json

from agents.plugin_capability_contract import validate_registered_tools
from . import tools


def register(ctx):
    schemas = json.loads(Path(__file__).with_name("schemas.json").read_text(encoding="utf-8"))
    validate_registered_tools(
        Path(__file__).with_name("plugin.yaml"),
        schemas,
        capability_to_tools={
            "form_draft": {"form_knowledge_candidate", "persist_formed_knowledge_candidate"},
            "read_draft": {"read_knowledge_candidate"},
            "approve": set(),
            "admit": set(),
            "activate": set(),
        },
    )
    ctx.register_tool(
        name="form_knowledge_candidate", toolset="knowledge_formation",
        schema=schemas["form_knowledge_candidate"], handler=tools.form_knowledge_candidate,
    )
    ctx.register_tool(
        name="read_knowledge_candidate", toolset="knowledge_formation",
        schema=schemas["read_knowledge_candidate"], handler=tools.read_knowledge_candidate,
    )
    ctx.register_tool(
        name="persist_formed_knowledge_candidate", toolset="knowledge_formation",
        schema=schemas["persist_formed_knowledge_candidate"],
        handler=tools.persist_formed_knowledge_candidate,
    )
