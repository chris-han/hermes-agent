"""Use the incumbent scoped installer and Hermes loaded module for native handlers.

This composes the existing NativeProtectedOperations startup registry. It does
not load a second plugin, grant an operation, register a native window, expose
credentials, or relax plugin isolation. The real protected original-window
provider separately admits each operation.
"""
from dataclasses import dataclass
from pathlib import Path
import re

from agents.governed_tool_context import resolve_authenticated_tool_context
from agents.native_protected_operation import NativeOperationSelection, RegisteredNativeOperation


@dataclass(frozen=True, repr=False)
class InstalledNativeRegistration:
    registration: RegisteredNativeOperation
    require_current: object


def bind_installed_native_registration(selection, observer, credential_owner):
    from agents.webapi.system_skill_service import installed_native_operation
    from hermes_cli.native_release_load import native_source_scope
    from hermes_cli.plugins import get_plugin_manager

    context = resolve_authenticated_tool_context()
    if (context is None or type(selection) is not NativeOperationSelection or not selection.valid()
            or selection.subject() != (context.user_id, context.workspace_id, context.organization_id)
            or not callable(observer)):
        raise PermissionError("NATIVE_INSTALLED_REGISTRATION_UNAVAILABLE")
    match = re.fullmatch(r"chris-han/semantier-skills/plugins/([a-z0-9][a-z0-9_-]*)", selection.plugin_id)
    if not match:
        raise PermissionError("NATIVE_INSTALLED_REGISTRATION_UNAVAILABLE")
    name = match.group(1)
    manager = get_plugin_manager()
    if Path(manager.home_path).resolve() != Path(context.hermes_home).resolve():
        raise PermissionError("NATIVE_INSTALLED_REGISTRATION_UNAVAILABLE")

    def resolve():
        if resolve_authenticated_tool_context() is not context or get_plugin_manager() is not manager:
            raise PermissionError("NATIVE_INSTALLED_REGISTRATION_UNAVAILABLE")
        root, declaration = installed_native_operation(context, name, selection.operation, selection.generation)
        release = declaration["release"]
        if (release["id"], release["version"], release["package_ref"], release["content_hash"],
                declaration["generation"], declaration["operation"]) != (
                selection.plugin_id, selection.release_version, selection.package_ref, "sha256:" + selection.content_hash,
                selection.generation, selection.operation):
            raise PermissionError("NATIVE_INSTALLED_REGISTRATION_UNAVAILABLE")
        return manager.native_operation_export(root, release["content_hash"], declaration["entry_sha256"])

    module, witness, factory = resolve()
    with native_source_scope(module.__name__, witness):
        handlers = factory(observer, credential_owner)
    if type(handlers) is not dict:
        raise PermissionError("NATIVE_INSTALLED_REGISTRATION_UNAVAILABLE")
    handler = handlers.get(selection.operation)
    if type(handler) is not RegisteredNativeOperation or not handler.valid():
        raise PermissionError("NATIVE_INSTALLED_REGISTRATION_UNAVAILABLE")

    def current():
        observed = resolve()
        if observed[0] is not module or observed[1] != witness or observed[2] is not factory:
            raise PermissionError("NATIVE_INSTALLED_REGISTRATION_UNAVAILABLE")

    current()

    def invoke(active):
        current()
        with native_source_scope(module.__name__, witness):
            result = handler.handler(active)
        current()
        return result

    return InstalledNativeRegistration(
        RegisteredNativeOperation(invoke, handler.receipt, handler.credentials), current,
    )


def compose_installed_native_operation(*, identity, gestures, selected, current_selection,
                                       authoritative_observer, credential_owner, last_send_proof,
                                       hosted_handoff=None):
    """Trusted native startup composition, one exact operation/loaded release.

    The existing active registrar retains its authoritative occurrence and
    rechecks both source/loaded module and installed generation at each guard.
    No public route or caller-generated selection is accepted here.
    """
    from agents.native_protected_operation import NativeProtectedOperations
    from agents.native_last_send_proof import NativeLastSendProofAuthority

    if not callable(current_selection) or type(last_send_proof) is not NativeLastSendProofAuthority:
        raise PermissionError("NATIVE_INSTALLED_REGISTRATION_UNAVAILABLE")
    binding = bind_installed_native_registration(selected, authoritative_observer, credential_owner)

    def current(actor, turn, plugin, operation):
        binding.require_current()
        observed = current_selection(actor, turn, plugin, operation)
        if type(observed) is not NativeOperationSelection or observed != selected:
            raise PermissionError("NATIVE_INSTALLED_REGISTRATION_UNAVAILABLE")
        return observed

    return NativeProtectedOperations(identity, current_selection=current, gestures=gestures,
                                     handlers={selected.registration_key(): binding.registration}, last_send_proof=last_send_proof,
                                     hosted_handoff=hosted_handoff)
