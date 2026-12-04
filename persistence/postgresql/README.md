# PostgreSQL persistence candidate

This is a focused DEVELOPMENT candidate on official upstream `aadbd976e18cb412bed8ae0b3e576882bb1882f0`, with the hosted registry/fence changes from PR #157399. The bundled provider resolves through the native `plugins.persistence` registry and refuses silently falling back to SQLite.

The candidate exposes 16 methods across partial sessions, runtime, admissions, and worker execution repositories. The maintained reservation supplies the admission checks and bootstrap identity digest. The maintained receipt transaction supplies assignment fencing, sequence checks, exact retry, and atomic terminal receipt and revision updates. The PostgreSQL transaction carries over the incumbent advisory lock and applies the native TurnFence.

Eight focused tests passed with disposable PostgreSQL and separate migration and application roles. The worker roundtrip reaches reservation, terminal receipt, admission settlement and replay after reopening the provider. The hosted fixture uses an injected pin resolver and checks that another tenant cannot open or use the first tenant's handle. Its shared application role exercises provider routing only. Bundled hosted scope resolution and database privilege isolation still require qualification.

PR #160383's provider class and auxiliary-store API are not included: the candidate retains the already-merged #157399 registry as the single provider discovery route. That is a narrow compatibility choice, not evidence that a future merge of #160383 is conflict-free. Auxiliary stores and full-provider qualification remain out of scope.
