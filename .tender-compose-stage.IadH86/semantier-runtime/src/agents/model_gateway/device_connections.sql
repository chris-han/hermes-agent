-- Explicit additive gateway migration; never applied from a request handler.
ALTER TABLE semantier_gateway.tokens ADD COLUMN IF NOT EXISTS account_id text;
ALTER TABLE semantier_gateway.tokens ADD COLUMN IF NOT EXISTS currency text;
CREATE TABLE IF NOT EXISTS semantier_gateway.device_connections (
 intent_ref text PRIMARY KEY, challenge text NOT NULL, idempotency_key text NOT NULL,
 request_hash text NOT NULL, context jsonb NOT NULL, status text NOT NULL DEFAULT 'pending'
 CHECK(status IN ('pending','approved','claimed','installed','denied','cancelled','expired','revoked')),
 created_at timestamptz NOT NULL DEFAULT now(), expires_at timestamptz NOT NULL,
 next_poll_at timestamptz, user_id text, organization_id text, workspace_id text,
 account_id text, currency text, continuation jsonb NOT NULL DEFAULT '{}',
 credential_expires_at timestamptz,
 claim_id text, token_id text REFERENCES semantier_gateway.tokens,
 encryption_key_id text, nonce bytea, ciphertext bytea, installed_generation integer,
 UNIQUE(challenge,idempotency_key)
);

ALTER TABLE semantier_gateway.device_connections ADD COLUMN IF NOT EXISTS credential_expires_at timestamptz;

INSERT INTO semantier_gateway.schema_version(version) VALUES(3) ON CONFLICT DO NOTHING;

-- Durable managed Windows registrations are independent of inference intents.
CREATE TABLE IF NOT EXISTS semantier_gateway.managed_devices (
 device_id text PRIMARY KEY, user_id text NOT NULL, organization_id text NOT NULL,
 workspace_id text NOT NULL, account_id text NOT NULL, currency text NOT NULL,
 public_key text NOT NULL, key_fingerprint text NOT NULL,
 platform text NOT NULL CHECK(platform='windows'),
 assurance text NOT NULL CHECK(assurance IN ('TPM_ATTESTED','NOT_VERIFIED')),
 attestation_ref text, status text NOT NULL CHECK(status IN ('active','revoked')),
 created_at timestamptz NOT NULL DEFAULT now(), last_seen_at timestamptz NOT NULL DEFAULT now(),
 revoked_at timestamptz, UNIQUE(user_id,key_fingerprint)
);
CREATE TABLE IF NOT EXISTS semantier_gateway.managed_device_challenges (
 challenge_id text PRIMARY KEY, user_id text NOT NULL, context jsonb NOT NULL,
 public_key text NOT NULL, expires_at timestamptz NOT NULL,
 consumed_at timestamptz, device_id text REFERENCES semantier_gateway.managed_devices
);
CREATE INDEX IF NOT EXISTS managed_devices_active_user
 ON semantier_gateway.managed_devices(user_id) WHERE status='active';

ALTER TABLE semantier_gateway.managed_devices
 ADD COLUMN IF NOT EXISTS managed_permissions jsonb NOT NULL DEFAULT '[]'
 CHECK(jsonb_typeof(managed_permissions)='array');
CREATE TABLE IF NOT EXISTS semantier_gateway.managed_device_requests (
 request_ref text PRIMARY KEY, device_id text NOT NULL REFERENCES semantier_gateway.managed_devices,
 context jsonb NOT NULL, expires_at timestamptz NOT NULL, consumed_at timestamptz
);

-- Owner-selected DEVELOPMENT key possession is not hardware attestation.
ALTER TABLE semantier_gateway.managed_devices DROP CONSTRAINT IF EXISTS managed_devices_assurance_check;
ALTER TABLE semantier_gateway.managed_devices ADD CONSTRAINT managed_devices_assurance_check CHECK(assurance IN ('TPM_ATTESTED','NOT_VERIFIED'));
ALTER TABLE semantier_gateway.managed_devices ALTER COLUMN attestation_ref DROP NOT NULL;
ALTER TABLE semantier_gateway.managed_devices DROP CONSTRAINT IF EXISTS managed_devices_attestation_check;
ALTER TABLE semantier_gateway.managed_devices ADD CONSTRAINT managed_devices_attestation_check CHECK(
 (assurance='TPM_ATTESTED' AND attestation_ref IS NOT NULL) OR
 (assurance='NOT_VERIFIED' AND attestation_ref IS NULL));

-- Separate additive family version preserves the incumbent Gateway v5 contract.
CREATE TABLE IF NOT EXISTS semantier_gateway.managed_device_schema_version (
 version integer PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO semantier_gateway.managed_device_schema_version(version) VALUES(2) ON CONFLICT DO NOTHING;
