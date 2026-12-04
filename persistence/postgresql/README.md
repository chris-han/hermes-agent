# PostgreSQL persistence candidate

This is a focused DEVELOPMENT candidate on official upstream `aadbd976e18cb412bed8ae0b3e576882bb1882f0`, with the hosted registry/fence changes from PR #157399. The bundled provider resolves through the native `plugins.persistence` registry and refuses silently falling back to SQLite.

The candidate exposes 47 methods across partial sessions, runtime, admissions, and worker execution repositories. This continuation adds the runtime mutation/retirement reads, admission lifecycle/read/typed-extra paths, and a narrow PostgreSQL transcript surface used by those transactions. The maintained reservation supplies the admission checks and bootstrap identity digest. The maintained receipt transaction supplies assignment fencing, sequence checks, exact retry, and atomic terminal receipt and revision updates. The PostgreSQL transaction carries over the incumbent advisory lock and applies the native TurnFence. Most of the newly added authority operations are independent native-contract implementations; they are not counted as incumbent code reuse.

The integrated registered-provider run passed 312 tests, failed 0, and skipped 90 across 12 files. A `-k postgresql` run isolated 45 passing PostgreSQL-parameter authority cases across runtime, admission lifecycle, read, and extras contracts; 85 selected cases skipped, primarily because broader capabilities remain false. Provider wiring and roundtrip suites add 11 passing real-PostgreSQL checks; the worker roundtrip reaches reservation, terminal receipt, admission settlement, and replay after reopening the provider. A direct PostgreSQL control upgraded a version-1 scope binding to version 2. The hosted fixture uses an injected pin resolver and checks that another tenant cannot open or use the first tenant's handle. Two tenant-specific application roles also exercise database privilege isolation: the second login cannot read the first tenant's schema. Bundled hosted scope resolution still requires qualification.

The PostgreSQL plugin registers the PR #160383 provider class through the single trusted PR #157399 registry. Auxiliary-store routing and full-provider qualification remain outside this slice.

## Contract coverage and source reuse

Count public methods on each annotated protocol in `PersistenceStore`, including inherited protocol methods once per attribute. The denominator includes the health protocol (2 methods) alongside the 22 repository attributes. Presence counts below include partial signatures and the no-op owner backfill. They measure code surface, not conformance.

| Provider attributes | Present | Required |
| --- | ---: | ---: |
| sessions | 9 | 85 |
| runtime | 9 | 26 |
| admissions | 27 | 34 |
| worker_executions | 2 | 65 |
| messages / lineage / search / usage / usage_analytics | 0 | 64 / 26 / 5 / 9 / 13 |
| bindings / coordination / routing | 0 | 23 / 78 / 24 |
| hosted_rooms / peers / replicas / driver / policy / attachments | 0 | 32 / 20 / 4 / 26 / 4 / 8 |
| maintenance / state_meta / profile_identity / health | 0 | 23 / 4 / 2 / 2 |
| Total | 47 | 577 |

The first 14 methods come from the retained PostgreSQL prototype. The two added worker methods are transaction adaptations from maintained fork `9dd0c5fcbc5e6847ea6f40a705cf45963ce8f48d`:

- `gateway/session_worker_reservation.py::reserve_admission_worker` supplies ownership and generation guards, execution identity, and the bootstrap digest. The candidate accepts a process identity already verified by the caller, as specified by the native repository.
- `hermes_state_runtime.py::apply_worker_receipt` supplies the epoch, assignment, exact replay and sequence checks and the atomic receipt, terminal status and session revision writes. The candidate handles the finish operation for the compute worker it reserves.
- Maintained `hermes_state_postgresql_schema.py` supplies two table shapes, `worker_executions` and `worker_receipts`. Maintained `hermes_state_backend.py::resolve_postgres_scope` supplies one local profile binding adapter. The transaction adapts incumbent writer serialization and adds the upstream turn fence.

The prior 14 exercised entry points remain historical evidence. The current selected contracts exercise additional runtime mutation and read methods, 25 admission operations, and the narrow message append/transcript reads used by boundary closure and transcript rewrites. The measured code delta from candidate base `6231e080ac` is 684 added / 24 removed lines in two production files, with no tests added in this checkpoint. This is distinct from the prior worker transaction adaptations: `reserve_admission_worker` and `apply_worker_receipt` remain the two identified incumbent operation adaptations, with incumbent `worker_executions` / `worker_receipts` table shapes. No broader incumbent reuse ratio or lifecycle maintenance-cost reduction is claimed. The selected worker contract files pass their registered-provider run, but their PostgreSQL cases remain skipped while capability flags are false. The full admission contract also remains skipped for PostgreSQL; 7 of 34 admission operations are absent (`match`, media retirement/holding, history mentions, settled media, and retired candidate reads). The repository capability flags remain false for authority fences, durable admissions, receipted writes and scope pinning, so whole-family conformance and Gateway qualification remain unestablished.


For embedded hosted qualification, the trusted registry factory accepts a host-owned `pinned_resolver`. The resolver takes the bound `StorePin` and returns a context manager that yields the governed PostgreSQL scope, login, and a principal verifier for the actual transaction connection. It must refuse an unknown or revoked pin. The provider enters that context at open and again for every transaction. A retained handle refuses a changed mapping or credential, and the authorization context stays open until the storage transaction ends. The fixture exercises this contract with two tenant logins. This slice does not supply a live Semantier principal-to-agent binding.
