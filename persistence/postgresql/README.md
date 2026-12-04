# PostgreSQL persistence candidate

This is a focused DEVELOPMENT candidate on official upstream `aadbd976e18cb412bed8ae0b3e576882bb1882f0`, with the hosted registry/fence changes from PR #157399. The bundled provider resolves through the native `plugins.persistence` registry and refuses silently falling back to SQLite.

The candidate implements partial `sessions`, `runtime`, and `admissions` repositories: 14 native methods are present, and 8 were exercised through the native provider assembly against a disposable real PostgreSQL database. The changed write transaction keeps the incumbent schema-specific advisory lock and UTC/search-path behavior, and checks the native `TurnFence` on the same transaction. The Semantier scope adapter follows the maintained canonical Workspace binding resolver; it does not treat a profile path as authority.

This is not the requested worker reservation/receipt slice. It has no `worker_executions` repository. The incumbent worker tables also omit the native reservation’s persisted profile, principal, PID, birth identity, and admission linkage. PR #157399's `StorePin(tenant, agent)` does not identify Semantier's Workspace/source-store tuple, so this provider refuses pinned scopes and cannot boot as a hosted Gateway store. Capability flags remain false for scope pinning, complete durable admissions, and receipted worker writes.

PR #160383's provider class and auxiliary-store API are not included: the candidate retains the already-merged #157399 registry as the single provider discovery route. That is a narrow compatibility choice, not evidence that a future merge of #160383 is conflict-free. Auxiliary stores and full-provider qualification remain out of scope.
