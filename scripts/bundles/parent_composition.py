"""Verify the generated parent-owned snapshot without rewriting its source."""
import hashlib
from importlib.util import cache_from_source
import json
from pathlib import Path, PurePosixPath


# Only client owners shared by signed registration, protected Work, Projects,
# the rule evaluator, and native speech are part of this distribution. A new
# hosted application or route must never enter via an unbounded src archive.
DESKTOP_SOURCES = frozenset({
    "src/agents/__init__.py",
    "src/agents/auth_db.py",
    "src/agents/auth_db_postgres.py",
    "src/agents/auth_session.py",
    "src/agents/coordination_association.py",
    "src/agents/core_file_scope.py",
    "src/agents/corework_execution.py",
    "src/agents/default_workspace_plugins.py",
    "src/agents/durable_protocol_versions.py",
    "src/agents/durable_responsibility.py",
    "src/agents/effect_outbox.py",
    "src/agents/gateway_identity.py",
    "src/agents/governed_tool_context.py",
    "src/agents/hermes_business_adapter.py",
    "src/agents/hermes_checkout.py",
    "src/agents/hermes_profile_binding.py",
    "src/agents/hermes_sdk_worker.py",
    "src/agents/hermes_upstream.py",
    "src/agents/identity_values.py",
    "src/agents/internal_continuation.py",
    "src/agents/job_store.py",
    "src/agents/model_gateway/__init__.py",
    "src/agents/model_gateway/account_sync_policy.py",
    "src/agents/model_gateway/account_sync_store.py",
    "src/agents/model_gateway/default_models.py",
    "src/agents/model_gateway/managed_device_proof.py",
    "src/agents/model_platform_admin.py",
    "src/agents/native_gesture_proof.py",
    "src/agents/native_hosted_handoff.py",
    "src/agents/native_hosted_turn.py",
    "src/agents/native_installed_registration.py",
    "src/agents/native_last_send_proof.py",
    "src/agents/native_main_identity.py",
    "src/agents/native_main_registration_owner.py",
    "src/agents/native_protected_operation.py",
    "src/agents/native_protected_session.py",
    "src/agents/native_protected_work.py",
    "src/agents/operations/collection-definition-v2.json",
    "src/agents/operations/metric-definition-v1.json",
    "src/agents/operations/metric-definition-v2.json",
    "src/agents/operations_admin.py",
    "src/agents/operations_journey.py",
    "src/agents/operations_store.py",
    "src/agents/operations_task_events.py",
    "src/agents/plugin_manifest.py",
    "src/agents/project_task_owner.py",
    "src/agents/runtime_memory_boundary.py",
    "src/agents/sandbox_scope.py",
    "src/agents/session_mode.py",
    "src/agents/sessiondb_dev_execution.py",
    "src/agents/sessiondb_dev_selector.py",
    "src/agents/sessiondb_principal.py",
    "src/agents/social_managed_owner.py",
    "src/agents/task_process_boundary.py",
    "src/agents/temporal_resolution.py",
    "src/agents/webapi/__init__.py",
    "src/agents/webapi/system_skill_service.py",
    "src/agents/workspace_binding_lookup.py",
    "src/agents/workspace_permissions.py",
    "src/agents/workspace_session_identity.py",
    "src/agents/workspace_session_logs.py",
    "src/contracts/__init__.py",
    "src/contracts/artifact_pin.py",
    "src/contracts/candidate_review.py",
    "src/contracts/canonical_source_ir.py",
    "src/contracts/decision_graph_projection.py",
    "src/contracts/evidence_location.py",
    "src/contracts/governed_graph.py",
    "src/contracts/knowledge_classification.py",
    "src/contracts/knowledge_conflict_review.py",
    "src/contracts/knowledge_temporal_state.py",
    "src/contracts/legal_evidence_recovery.py",
    "src/contracts/meeting_delivery.py",
    "src/contracts/normative_conflict.py",
    "src/contracts/normative_schema.py",
    "src/contracts/normative_semantics.py",
    "src/contracts/ontology_admission.py",
    "src/contracts/ontology_building.py",
    "src/contracts/ontology_paired_evaluation.py",
    "src/contracts/ontology_quality.py",
    "src/contracts/ontology_validation.py",
    "src/contracts/operations_schedule.py",
    "src/contracts/platform_data_pipeline.py",
    "src/contracts/project_case_work_binding.py",
    "src/contracts/project_continuity.py",
    "src/contracts/runtime_semantic_source_region.py",
    "src/contracts/semantic_kernel.py",
    "src/contracts/social_draft_receipt.py",
    "src/contracts/source_consumer_verification.py",
    "src/contracts/validation_contract.py",
    "src/contracts/workflow_execution.py",
    "src/eos/__init__.py",
    "src/eos/artifact_hashing.py",
    "src/plugins/sensevoice_stt/README.md",
    "src/plugins/sensevoice_stt/__init__.py",
    "src/plugins/sensevoice_stt/plugin.yaml",
    "src/plugins/sensevoice_stt/provider.py",
    "src/plugins/sensevoice_stt/requirements.txt",
    "src/prompts/agents/DESKTOP_BROWSER_CONTEXT.md",
    "src/prompts/agents/DESKTOP_BROWSER_TARGET_INTENT.json",
    "src/prompts/agents/SOUL.md",
    "src/prompts/chat/native-duplex-interaction.json",
    "src/prompts/chat/native-duplex-voice.json",
    "src/runtime_paths.py",
    "src/semantier/__init__.py",
    "src/semantier/cognitive_context/__init__.py",
    "src/semantier/cognitive_context/models.py",
    "src/semantier/cognitive_context/service.py",
    "src/semantier/cognitive_context/store.py",
    "src/semantier/cognitive_context/telemetry.py",
    "src/semantier/knowledge_feature_packs/__init__.py",
    "src/semantier/knowledge_feature_packs/canonical_source_ir_adapter.py",
    "src/semantier/knowledge_feature_packs/canonical_source_ir_native_adapter.py",
    "src/semantier/knowledge_feature_packs/evidence_selector_builder.py",
    "src/services/__init__.py",
    "src/services/core_work_service.py",
    "src/services/deterministic_rule_evaluator.py",
    "src/services/normative_conflict_analysis.py",
    "src/services/ontology_rule_plan_compiler.py",
    "src/services/runtime_errors.py",
    "src/storage/__init__.py",
    "src/storage/coordination_sqlite_rpc_connection.py",
    "src/storage/filesystem_primitives.py",
    "src/storage/governed_file_io.py",
    "src/storage/hosted_postgres.py",
    "src/storage/project_continuity_fence.py",
    "src/storage/types.py",
})

def verify_desktop_sources(parent: Path, manifest: dict, *, baked: bool = False) -> None:
    """The tree and signed input records must agree with the desktop inventory."""
    bound = {entry["path"] for entry in manifest["files"] if entry["path"].startswith("src/")}
    actual = {p.relative_to(parent).as_posix() for p in (parent / "src").rglob("*") if p.is_file()}
    if baked:
        # Only the preparation tree has these caches. The source snapshot and
        # filtered MSIX must contain exactly the pinned source inventory.
        actual.difference_update(
            Path(cache_from_source(key)).as_posix() for key in DESKTOP_SOURCES if key.endswith(".py")
        )
    if actual != DESKTOP_SOURCES or bound != DESKTOP_SOURCES:
        delta = (actual ^ DESKTOP_SOURCES) | (bound ^ DESKTOP_SOURCES)
        raise ValueError("Windows embedded Runtime inventory mismatch: " + ", ".join(sorted(delta)[:6]))


def verify(parent: Path):
    parent = parent.resolve()
    manifest = json.loads((parent / 'composition.json').read_text(encoding='utf-8-sig'))
    seen = set()
    for entry in manifest['files']:
        key = entry['path']
        relative = PurePosixPath(key)
        path = parent.joinpath(*relative.parts)
        if (key in seen or relative.is_absolute() or '\\' in key
                or any(p in {'.', '..'} for p in relative.parts)
                or path.is_symlink() or not path.resolve().is_relative_to(parent)
                or any(p.is_symlink() for p in path.parents if p != parent.parent)
                or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']):
            raise ValueError('parent composition integrity mismatch: ' + key)
        seen.add(key)
    return manifest


def preflight_snapshot(source: Path, revision: str, *, target: str) -> None:
    """Verify the frozen product inputs through the same archive as packaging."""
    from tempfile import TemporaryDirectory

    from pm.features import distribution_extras
    from scripts.bundles.payload import snapshot

    if distribution_extras(source, target=target) is None:
        return
    with TemporaryDirectory(prefix="hermes-composition-preflight-") as directory:
        staged = Path(directory) / "snapshot"
        snapshot(source, revision, staged, include=("semantier-runtime",))
        manifest = verify(staged / "semantier-runtime")
        verify_desktop_sources(staged / "semantier-runtime", manifest)
        print(f"Parent composition preflight: {len(manifest['files'])} files verified", flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('parent', type=Path)
    args = parser.parse_args()
    result = verify(args.parent)
    print(json.dumps({'parent_commit': result['parent_commit'], 'verified_files': len(result['files'])}))
