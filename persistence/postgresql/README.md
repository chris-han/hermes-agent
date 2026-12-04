# PostgreSQL persistence candidate

This is a focused DEVELOPMENT candidate on official upstream `aadbd976e18cb412bed8ae0b3e576882bb1882f0`, with the hosted registry/fence changes from PR #157399. The bundled provider resolves through the native `plugins.persistence` registry and refuses silently falling back to SQLite.

The candidate currently exposes 96 methods across partial sessions, runtime, admissions, worker execution, bindings, coordination, routing, and one supporting maintenance operation. This continuation adds runtime delete-footprint and ledger reads, local binding receipt reservation/reset and reads, legacy adoption discovery, session routing, turn leases, and the minimal delegation dispatch/completion/delivery path. These are partial repository implementations; method presence is not family conformance. The maintained reservation supplies admission checks and the bootstrap identity digest. The maintained receipt transaction supplies assignment fencing, sequence checks, exact retry, and atomic terminal receipt and revision updates. The PostgreSQL transaction carries over the incumbent advisory lock and applies the native TurnFence. Most newly added authority and worker operations are independent native-contract implementations; they are not counted as incumbent code reuse.

The latest focused registered-provider run across runtime, delete footprint, bindings, and caller-gap authority contracts passed 54 tests and skipped 7 (123 unrelated cases deselected), with no failures. The skips are capability-gated cases and do not qualify the full bindings, coordination, runtime, or worker families. The earlier 15-file authority/admissions/worker run passed 448 and skipped 99; the current focused run supplements that evidence with the PostgreSQL local-lineage, delete, binding, pending-ledger, delegation-delivery, and history-binding paths. A PostgreSQL-only selection across provider wiring, authority roundtrip, runtime, admission lifecycle/read/extras/media contracts passed 89 and skipped 8 (173 unrelated cases deselected). Provider wiring and roundtrip are included in that count; the worker roundtrip reaches reservation, terminal receipt, admission settlement, and replay after reopening the provider. A direct PostgreSQL control upgraded a version-1 scope binding to version 2. The hosted fixture uses an injected pin resolver and checks that another tenant cannot open or use the first tenant's handle. Two tenant-specific application roles also exercise database privilege isolation: the second login cannot read the first tenant's schema. Bundled hosted scope resolution still requires qualification.

The PostgreSQL plugin registers the PR #160383 provider class through the single trusted PR #157399 registry. Auxiliary-store routing and full-provider qualification remain outside this slice.

## Contract coverage and source reuse

Count public methods on each annotated protocol in `PersistenceStore`, including inherited protocol methods once per attribute. The denominator includes the health protocol (2 methods) alongside the 22 repository attributes. Presence counts below include partial signatures and the no-op owner backfill. They measure code surface, not conformance.

| Provider attributes | Present | Required |
| --- | ---: | ---: |
| sessions | 10 | 85 |
| runtime | 24 | 26 |
| admissions | 34 | 34 |
| worker_executions | 8 | 65 |
| messages / lineage / search / usage / usage_analytics | 0 | 64 / 26 / 5 / 9 / 13 |
| bindings / coordination / routing | 9 / 9 / 1 | 23 / 78 / 24 |
| hosted_rooms / peers / replicas / driver / policy / attachments | 0 | 32 / 20 / 4 / 26 / 4 / 8 |
| maintenance / state_meta / profile_identity / health | 1 / 0 / 0 / 0 | 23 / 4 / 2 / 2 |
| Total | 96 | 577 |

The first 14 methods come from the retained PostgreSQL prototype. The two added worker methods are transaction adaptations from maintained fork `9dd0c5fcbc5e6847ea6f40a705cf45963ce8f48d`:

- `gateway/session_worker_reservation.py::reserve_admission_worker` supplies ownership and generation guards, execution identity, and the bootstrap digest. The candidate accepts a process identity already verified by the caller, as specified by the native repository.
- `hermes_state_runtime.py::apply_worker_receipt` supplies the epoch, assignment, exact replay and sequence checks and the atomic receipt, terminal status and session revision writes. The candidate handles the finish operation for the compute worker it reserves.
- Maintained `hermes_state_postgresql_schema.py` supplies two table shapes, `worker_executions` and `worker_receipts`. Maintained `hermes_state_backend.py::resolve_postgres_scope` supplies one local profile binding adapter. The transaction adapts incumbent writer serialization and adds the upstream turn fence.

The prior 14 exercised entry points remain historical evidence. The current selected contracts exercise 24 runtime methods, all 34 admission methods, eight worker execution methods, and the narrow message append/transcript reads used by boundary closure and transcript rewrites. The integrated 15-file authority/admissions/worker run passed 448 and skipped 99; the runtime, picks and reads subset passed 79 and skipped 2, and the full picks file passed 27 after the final replay-order correction. The measured code delta from candidate base `6231e080ac` is 1,950 added / 48 removed production lines across `_store.py`, `_workers.py`, `migration.py` and `_backend.py`. This batch's `test_worker_executions_contract.py` run passed 55 cases while `receipted_writes` was temporarily enabled to exercise the gated PostgreSQL cases; the committed capability is false. This is distinct from the prior worker transaction adaptations: `reserve_admission_worker` and `apply_worker_receipt` remain the two identified incumbent operation adaptations, with incumbent `worker_executions` / `worker_receipts` table shapes. No broader incumbent reuse ratio or lifecycle maintenance-cost reduction is claimed. The admissions protocol has complete method presence and its selected PostgreSQL cases pass; five admission cases that require receipted-worker behavior remain skipped because `receipted_writes` is false. The rest of the worker PostgreSQL contract families remain gated. `authority_fences` and `durable_admissions` are enabled for their independently passing operation contracts; `receipted_writes` and `scope_pinning` remain false. Whole worker-family conformance and Gateway qualification remain unestablished.


For embedded hosted qualification, the trusted registry factory accepts a host-owned `pinned_resolver`. The resolver takes the bound `StorePin` and returns a context manager that yields the governed PostgreSQL scope, login, and a principal verifier for the actual transaction connection. It must refuse an unknown or revoked pin. The provider enters that context at open and again for every transaction. A retained handle refuses a changed mapping or credential, and the authorization context stays open until the storage transaction ends. The fixture exercises this contract with two tenant logins. This slice does not supply a live Semantier principal-to-agent binding.
