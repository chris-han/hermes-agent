"""Read an already allocated workspace without executing provisioning DDL."""


def existing_allocated_workspace(connection, user):
    """Return a verified existing schema or None; never allocate a workspace."""
    from agents.workspace_storage_provisioning import registered_workspace_scope

    user_id, workspace_id = user.get('user_id'), user.get('workspace_id')
    if not isinstance(user_id, str) or not user_id or not isinstance(workspace_id, str) or not workspace_id:
        raise ValueError('canonical workspace identity required')
    row = connection.execute("""SELECT b.user_id,b.workspace_id,b.tenant_id,b.source_store_id,
        b.schema_name,b.hermes_home,u.payload_json,c.workspace_root,
        COALESCE((to_jsonb(c)->>'version')::integer, 1)
        FROM semantier_identity.workspace_runtime_bindings b
        JOIN semantier_identity.users u ON u.user_id=b.user_id
        JOIN semantier_identity.workspace_provisioning_contract c ON c.singleton=1
        WHERE b.user_id=%s AND b.workspace_id=%s""", (user_id, workspace_id)).fetchone()
    if row is None:
        return None
    values = tuple(row.values()) if hasattr(row, 'values') else tuple(row)
    registered_workspace_scope(values[:7], values[7], pooled=values[8] == 2)
    return values[4]
