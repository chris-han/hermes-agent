# fts5_cjk — cjk_unicode61 FTS5 tokenizer

unicode61 + CJK character bigrams (Lucene CJKAnalyzer semantics). Fixes
1-2 char Korean/Chinese/Japanese terms falling through to LIKE full-table
scans in session search.

Build & install to `~/.hermes/lib/`:

    ./build.sh

Uses the system `sqlite3ext.h` when available, else the vendored copy in
`vendor/` — no libsqlite3-dev required.

Once the extension is installed, the next `SessionDB` open creates the
`messages_fts_cjk` index (external-content, tool rows excluded — same v23
storage discipline as the other indexes). On a populated database, run

    hermes sessions optimize-storage

to backfill it; new messages are indexed live either way. Set
`sessions.cjk_fts: false` in `~/.hermes/config.yaml` to disable. Override
the .so location with `HERMES_FTS5_CJK_SO`.

Contributed by Soju06 (PR #65544).

## Persistent index compatibility

The extension reports its term semantics via `hermes_fts5_cjk_revision()`.
SessionDB records that revision with the CJK postings, separately from the
FTS storage-layout version. Update the semantic revision when changing
token boundaries, folding, or any behavior that changes which terms match.
A rebuild of the binary alone does not require changing the revision.

Missing or mismatched provenance does not certify old postings. SessionDB
falls back to existing trigram/LIKE search, and `hermes sessions optimize-storage`
rebuilds using the loaded, versioned extension. Canonical messages are kept.
A version-aware reader will not read a differently versioned index. Before
changing tokenizer semantics in a shared store, retire writers predating
the version check; they only know the original CJK index contract.

