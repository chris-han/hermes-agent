-- Explicit owner migration. Physical provider authority replaces Proxy metadata;
-- existing deployments remain account-scoped policy bindings to these versions.
CREATE TABLE IF NOT EXISTS semantier_gateway.physical_model_versions (
  organization_id text NOT NULL, model_id text NOT NULL, revision text NOT NULL,
  body jsonb NOT NULL, actor_user_id text NOT NULL,
  produced_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (organization_id,model_id,revision)
);
CREATE TABLE IF NOT EXISTS semantier_gateway.physical_models (
  organization_id text NOT NULL, model_id text NOT NULL, model_name text NOT NULL,
  revision text NOT NULL,
  PRIMARY KEY (organization_id,model_id), UNIQUE (organization_id,model_name),
  FOREIGN KEY (organization_id,model_id,revision)
    REFERENCES semantier_gateway.physical_model_versions(organization_id,model_id,revision)
);
CREATE OR REPLACE FUNCTION semantier_gateway.reject_physical_version_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
  RAISE EXCEPTION 'physical provider versions are append-only';
END $$;
DROP TRIGGER IF EXISTS immutable ON semantier_gateway.physical_model_versions;
CREATE TRIGGER immutable BEFORE UPDATE OR DELETE ON semantier_gateway.physical_model_versions
FOR EACH ROW EXECUTE FUNCTION semantier_gateway.reject_physical_version_mutation();
INSERT INTO semantier_gateway.schema_version(version) VALUES(4) ON CONFLICT DO NOTHING;
