-- Shared public collection registry: EOS owner; no independent store or raw corpus.
CREATE TABLE IF NOT EXISTS platform_public_data_grants (
    pipeline_id TEXT PRIMARY KEY,
    source_key TEXT NOT NULL UNIQUE,
    generation INTEGER NOT NULL CHECK(generation >= 1),
    active INTEGER NOT NULL CHECK(active IN (0,1)),
    policy_json TEXT NOT NULL,
    policy_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    revoked_at TEXT,
    current_release_id TEXT,
    current_observed_at TEXT
);
CREATE TABLE IF NOT EXISTS platform_public_data_releases (
    release_id TEXT PRIMARY KEY,
    pipeline_id TEXT NOT NULL REFERENCES platform_public_data_grants(pipeline_id),
    generation INTEGER NOT NULL,
    revision_digest TEXT NOT NULL,
    pin_json TEXT NOT NULL,
    pin_hash TEXT NOT NULL,
    published_at TEXT NOT NULL,
    UNIQUE(pipeline_id, generation, revision_digest)
);
CREATE INDEX IF NOT EXISTS idx_platform_public_releases
    ON platform_public_data_releases(pipeline_id, generation, published_at, release_id);

CREATE TABLE IF NOT EXISTS platform_public_data_policy_events (
    event_id TEXT PRIMARY KEY,
    pipeline_id TEXT NOT NULL REFERENCES platform_public_data_grants(pipeline_id),
    generation INTEGER NOT NULL,
    event_kind TEXT NOT NULL,
    policy_json TEXT NOT NULL,
    policy_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- Only actual successful native Work observations. No inferred legacy history.
CREATE TABLE IF NOT EXISTS platform_public_data_occurrences (
    occurrence_id TEXT PRIMARY KEY,
    pipeline_id TEXT NOT NULL REFERENCES platform_public_data_grants(pipeline_id),
    generation INTEGER NOT NULL,
    ordinal INTEGER NOT NULL CHECK(ordinal > 0),
    release_id TEXT NOT NULL REFERENCES platform_public_data_releases(release_id),
    observation_json TEXT NOT NULL,
    observation_hash TEXT NOT NULL,
    UNIQUE(pipeline_id, generation, ordinal)
);
CREATE TABLE IF NOT EXISTS platform_public_data_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    release_id TEXT NOT NULL REFERENCES platform_public_data_releases(release_id),
    binding_hash TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    snapshot_hash TEXT NOT NULL,
    UNIQUE(release_id, binding_hash)
);
-- The terminal receipt embeds the ordered comparison, including both
-- occurrence IDs. Equal snapshot pairs can recur on different Work ticks.
CREATE TABLE IF NOT EXISTS platform_public_data_derivations (
    occurrence_id TEXT NOT NULL REFERENCES platform_public_data_occurrences(occurrence_id),
    attempt INTEGER NOT NULL CHECK(attempt >= 0),
    snapshot_id TEXT REFERENCES platform_public_data_snapshots(snapshot_id),
    receipt_json TEXT NOT NULL,
    receipt_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(occurrence_id, attempt)
);
