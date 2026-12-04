# PostgreSQL persistence candidate

Continuation evidence (2026-12-05): the serial disposable-real-PostgreSQL contract selections now pass for turn-write fencing (108/108); runtime and admissions (228 passed, 7 skipped); worker execution, operations and receipts (243 passed, 7 skipped); and bindings, lineage, coordination, handoff, delegation, delivery and subagent ledgers (444 passed, 21 skipped). The mutation-command contract passes 62 with 1 reference-only skip; worker-session contracts pass 71; admission media/gate and runtime-pick selections pass 60; provider wiring passes 4; and the registered-provider restart, tenant isolation, stale-fence and host-revocation roundtrip passes 9. The remaining skips are capability-specific physical-store replacement, SQLite-assembly process reproof, reference-only failpoint injection, and unsupported in-memory reopen behavior; the six reference failpoint witnesses are not PostgreSQL qualification. Exact test selection and fixture use are recorded below. No full PersistenceStore, Gateway or product admission claim follows from these selected families.

This is a focused DEVELOPMENT candidate on official upstream `aadbd976e18cb412bed8ae0b3e576882bb1882f0`, with the hosted registry/fence changes from PR #157399. The bundled provider resolves through the native `plugins.persistence` registry and refuses silently falling back to SQLite.

The machine-assisted protocol inventory now finds 288 of 577 public method slots present, including inherited methods once per repository attribute. This is method presence only. The selected authority and worker families exercise admission receipt replay, runtime mutation receipts, worker reservation/adoption/finish and usage receipts, binding history and lineage, coordination leases, delegation/subagent ledgers, delivery obligations, transcript replacement/rewrites and compression continuation. Contract suites are registered across in-memory reference, native SQLite and PostgreSQL. Per-backend accounting across the 27 selected contract files reports reference 381 passed / 8 skipped, SQLite 377 / 12 and PostgreSQL 373 / 16; all three have zero failures, and the accounting check reported no violations. Including the separate provider-wiring and connected real-PG roundtrip files, the serial runner reports 1,229 passed, 0 failed and 38 skipped. The candidate reuses incumbent reservation, receipt, handoff, lock and schema behavior where identified below; the PostgreSQL operation bodies added for authority and worker protocols are otherwise independent native-contract implementations, not counted as incumbent source reuse.

The PostgreSQL and backend assemblies now advertise `transactional_claims` and `receipted_writes`; their selected gated worker/binding/runtime contract cases pass on PostgreSQL and the retained native SQLite/reference implementations. PostgreSQL's 16 skips comprise one physical-admin case, 12 reference-only crash-window injection cases and three multiprocess reproof cases that specifically reassemble SQLite in child processes. SQLite's 12 skips are the same reference-only crash-injection cases. The in-memory skips are unsupported cross-process/reopen/physical-admin capabilities and one reference-only rotating-publication case. The measured incumbent adaptations remain bounded to admission worker reservation, worker receipt application, five handoff transitions, the two worker table shapes, writer serialization, and the provider's native turn-fence integration. No broad reuse ratio or maintenance-cost reduction is claimed.

Current batch evidence, all through `scripts/run_tests.sh -j 1` and the private fixture `/mnt/wsl/f-linux/.private/hermes-pg-authority-worker-lifecycle/fixture.json`. The family totals below are the runner's aggregate across in-memory, SQLite and PostgreSQL; provider-specific accounting is reported in the opening paragraph:

- Turn-write family: `tests/contracts/hosted/test_turn_write_families_contract.py`, 108 passed across all three backends. This includes normal writes, next-claim/takeover refusal, and no-partial-state checks for 12 write families.
- Runtime/admission: six selected authority files, 228 passed and 7 skipped. The additional mutation-command file passed 62 with 1 skip; admission gate/media and runtime-pick files passed 60; worker-session file passed 71.
- Worker lifecycle: five execution/operation/receipt/authority files, 243 passed and 7 skipped after capability gates were enabled.
- Bindings/coordination: eight selected files, 444 passed and 21 skipped. The coordination file was rerun after the two-scope harness correction: 40 passed and 10 skipped.
- Registered provider: provider wiring 4 passed; authority roundtrip 9/9 passed on real PostgreSQL with the retained parent adapter at `9f8e6969b7462537f35950a6f84deff89f004baf` and incumbent donor at `9dd0c5fcbc5e6847ea6f40a705cf45963ce8f48d`. This includes cold reopen, competing claims, tenant isolation, stale fence and registry revocation.

The coordination contract treats physical store replacement as capability-dependent (`physical_admin` is false for PostgreSQL). It also asserts that an unrequested local profile path cannot mint a governed scope; the PostgreSQL case expects the explicit-scope refusal. The contract adapter maps only the two predeclared profile homes. The serial runner is required because one fixture provisions and clears the task schemas.

The PostgreSQL plugin registers the PR #160383 provider class through the single trusted PR #157399 registry. Auxiliary-store routing and full-provider qualification remain outside this slice.

Historical fixture note: an earlier roundtrip attempt mixed the candidate and current-main Hermes module trees and failed before the host-registry assertion. The current 9/9 roundtrip listed above uses the exact retained parent adapter and donor directories, avoiding that import mix. The serial runner is required because the registered backend clears and provisions schemas in one shared disposable database.

A same-scope disposable-PostgreSQL diagnostic ran session create, epoch begin, and session read through one store handle. It observed 3 connections and 3 distinct PostgreSQL backend PIDs, confirming per-operation connection churn for this path; it does not measure latency or production load. The generic provider still revalidates its scoped binding and principal on each transaction. This slice does not add a pool because it has not established a process-owned, role-specific lifecycle that preserves those checks and credential revocation. Any reuse must be owned by the host connection lifecycle and bounded to one verified DSN/role; the measured limitation is handed back to that owner rather than hidden behind a provider-local cache.

Historical pre-consolidation sweep: an earlier serial run of 11 binding and coordination files produced 27 passed, 138 failed, and 6 skipped before the handoff, turn-lease, binding API, delivery, delegation and subagent implementations. Current selected outcomes are listed in the continuation evidence above; neither sweep establishes complete provider-family conformance.

## Contract coverage and source reuse

Count public methods on each annotated protocol in `PersistenceStore`, including inherited protocol methods once per attribute. The denominator includes the health protocol (2 methods) alongside the 22 repository attributes. Presence counts below include partial signatures and the no-op owner backfill. They measure code surface, not conformance.

| Provider attributes | Present | Required |
| --- | ---: | ---: |
| sessions | 18 | 85 |
| runtime | 26 | 26 |
| admissions | 34 | 34 |
| worker_executions | 65 | 65 |
| messages / lineage / search / usage / usage_analytics | 14 / 14 / 0 / 8 / 0 | 64 / 26 / 5 / 9 / 13 |
| bindings / coordination / routing | 22 / 78 / 4 | 23 / 78 / 24 |
| hosted_rooms / peers / replicas / driver / policy / attachments | 0 | 32 / 20 / 4 / 26 / 4 / 8 |
| maintenance / state_meta / profile_identity / health | 1 / 2 / 0 / 2 | 23 / 4 / 2 / 2 |
| Total | 288 | 577 |

The first 14 methods come from the retained PostgreSQL prototype; this is candidate carry-forward, not reuse credited to the incumbent. The incumbent provenance for the implementation is bounded as follows:

| Group | Provenance and implementation type | Residual dependency / limit |
| --- | --- | --- |
| Admission worker reservation | `gateway/session_worker_reservation.py::reserve_admission_worker` adapted into the native PostgreSQL repository transaction | Ownership/generation and committed execution identity are retained; the PostgreSQL method is not a runtime import of the donor. |
| Worker receipt | `hermes_state_runtime.py::apply_worker_receipt` transaction behavior adapted to native receipt, terminal status and revision writes | Candidate scopes the operation with its admission epoch and PostgreSQL transaction; broader donor worker paths are not imported. |
| Handoff lifecycle | Five incumbent request/claim/complete/fail/stale-running transitions adapted from `hermes_state_gateway.py` and `hermes_state_postgresql_runtime.py` | Candidate adds settled-state checks, reads and native repository contracts; this is transaction adaptation, not wholesale module reuse. |
| Worker schema and write ownership | Two table shapes from `hermes_state_postgresql_schema.py`; writer serialization pattern adapted, plus the native upstream turn fence | DDL and fencing are implemented in the candidate provider and are not a shared external schema authority. |
| Scope boundary | `hermes_state_backend.py::resolve_postgres_scope` informs the local profile-to-scope adapter | Hosted registry pinning and principal verification remain owned by the Semantier parent adapter. |
| Remaining selected authority/worker methods | Independently implemented native PostgreSQL operations and supporting session/message/lineage writes | Not counted as incumbent code reuse. |

No donor module is a runtime dependency of the PostgreSQL provider. Existing Hermes `session_rules` helpers remain dependencies for established owner, history, media, activity, automation and payload semantics; this continuation neither removes nor duplicates those owners. The overall native protocol remains incomplete and the selected contract surface is not full Gateway conformance.

The detailed worker adaptations are:

- `gateway/session_worker_reservation.py::reserve_admission_worker` supplies ownership and generation guards, execution identity, and the bootstrap digest. The candidate accepts a process identity already verified by the caller, as specified by the native repository.
- `hermes_state_runtime.py::apply_worker_receipt` supplies the epoch, assignment, exact replay and sequence checks and the atomic receipt, terminal status and session revision writes. The candidate handles the finish operation for the compute worker it reserves.
- Maintained `hermes_state_gateway.py` and `hermes_state_postgresql_runtime.py` supply the five handoff state transitions adapted here: request, claim, complete, fail, and stale-running reclaim. The candidate adds settled-state checks and handoff reads to satisfy the native PostgreSQL contract.
- Maintained `hermes_state_postgresql_schema.py` supplies two table shapes, `worker_executions` and `worker_receipts`. Maintained `hermes_state_backend.py::resolve_postgres_scope` supplies one local profile binding adapter. The transaction adapts incumbent writer serialization and adds the upstream turn fence.

The exact worker protocol method-name intersection is 65/65, with partial semantics still possible. Since candidate base `c76837f494`, provider production files have 5,414 added and 119 removed lines; test/harness files have 261 added and 7 removed lines; this includes all intervening candidate commits, not only the current uncommitted batch. Against the immediate prior push `909a017cdd7`, the new implementation and fixture/test correction diff is recorded by the current Git diff. Existing maintained behavior adapted here is bounded to `reserve_admission_worker`, `apply_worker_receipt`, five handoff transitions, incumbent worker table shapes, writer serialization and the upstream turn fence. Remaining provider operations are independent implementations; no broader reuse ratio or lifecycle maintenance-cost reduction is claimed. Capability flags `authority_fences`, `durable_admissions`, `transactional_claims` and `receipted_writes` are enabled and their selected contracts pass; `scope_pinning` remains false. Whole PersistenceStore, Gateway and product admission qualification remain unestablished.


For embedded hosted qualification, the trusted registry factory accepts a host-owned `pinned_resolver`. The resolver takes the bound `StorePin` and returns a context manager that yields the governed PostgreSQL scope, login, and a principal verifier for the actual transaction connection. It must refuse an unknown or revoked pin. The provider enters that context at open and again for every transaction. A retained handle refuses a changed mapping or credential, and the authorization context stays open until the storage transaction ends. The fixture exercises this contract with two tenant logins. This slice does not supply a live Semantier principal-to-agent binding.
