CREATE SCHEMA IF NOT EXISTS semantier_filex;
CREATE TABLE IF NOT EXISTS semantier_filex.schema_version (
    version integer PRIMARY KEY, installed_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS semantier_filex.bindings (
    user_id text PRIMARY KEY REFERENCES semantier_identity.users(user_id),
    workspace_id text UNIQUE NOT NULL REFERENCES semantier_identity.workspace_runtime_bindings(workspace_id),
    workspace_root text UNIQUE NOT NULL,
    filex_user_id bigint UNIQUE NOT NULL CHECK (filex_user_id > 0),
    remote_root text UNIQUE NOT NULL,
    token text NOT NULL,
    token_id bigint UNIQUE NOT NULL CHECK (token_id > 0),
    status text NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE','REVOKED')),
    revision bigint NOT NULL DEFAULT 1 CHECK (revision > 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE semantier_filex.bindings ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE','REVOKED'));
CREATE UNIQUE INDEX IF NOT EXISTS filex_binding_bearer_unique ON semantier_filex.bindings(token);
CREATE TABLE IF NOT EXISTS semantier_filex.installation (
    singleton integer PRIMARY KEY CHECK(singleton=1),
    provenance text NOT NULL CHECK(provenance IN ('fresh','migrated')),
    source_store_id text NOT NULL,
    source_sha256 text NOT NULL CHECK(source_sha256 ~ '^[a-f0-9]{64}$'),
    expected_rows jsonb NOT NULL CHECK(jsonb_typeof(expected_rows)='object'),
    created_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO semantier_filex.schema_version(version) VALUES (2) ON CONFLICT DO NOTHING;

-- Serialize Identity changes with FileX transactions that need a current owner.
DROP FUNCTION IF EXISTS semantier_filex.lock_active_binding_owner(text,text,text);
CREATE OR REPLACE FUNCTION semantier_filex.fence_identity_user_change() RETURNS trigger
LANGUAGE plpgsql SECURITY INVOKER SET search_path = pg_catalog
AS $$
BEGIN
    PERFORM pg_advisory_xact_lock(hashtextextended('filex-binding:' || OLD.user_id, 0));
    RETURN NULL;
END;
$$;
REVOKE ALL ON FUNCTION semantier_filex.fence_identity_user_change() FROM PUBLIC;
DROP TRIGGER IF EXISTS filex_binding_identity_fence ON semantier_identity.users;
CREATE TRIGGER filex_binding_identity_fence
AFTER UPDATE OR DELETE ON semantier_identity.users
FOR EACH ROW EXECUTE FUNCTION semantier_filex.fence_identity_user_change();
INSERT INTO semantier_filex.schema_version(version) VALUES (3) ON CONFLICT DO NOTHING;
