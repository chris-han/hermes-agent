# Building the Desktop Installers

Use the complete bundle builder for release artifacts. Ordinary `dist:*`
commands package the current desktop build; they do not stage a fresh runtime.

## Artifact and update ownership

| Target | Artifact | Update owner |
|---|---|---|
| Windows x64 / ARM64, sideload | Signed per-architecture MSIX packages, combined into a universal `.msixbundle`; `.appinstaller` descriptor | Windows App Installer |
| Windows x64 / ARM64, Store | Store-identity MSIX packages and a separate Store bundle | Microsoft Store |
| macOS ARM64 / x64 | Signed, notarized `Hermes.app` in DMG and ZIP artifacts | `electron-updater` with Squirrel.Mac |
| Linux x64 / ARM64 | Local builder can produce AppImage | External replacement; Linux desktop release legs are disabled |

The normal MSIX targets Windows 10 22H2 (`10.0.19045.0`) and Windows 11
using the same bundled local runtime, not a remote-only variant. The standard
manifest does not register the Windows 11-specific Copilot hardware key.
Ordinary launch aliases and the Hermes protocol remain supported. The source
script support range is separate from this manifest floor: native installation,
security and runtime qualification on Windows 10 22H2 and Windows 11 are required
before claiming compatibility. Run `npm run test:desktop:msix:compatibility`
for the source-only manifest/alias contract before the actual MSIX build.
Windows desktop packaging uses MSIX, not NSIS or MSI.

`bundled` carries the local runtime. `store` carries the same runtime under
Partner Center's package identity. `light` is a remote-only client without
Python or a local agent. Light has build/feed support but no release matrix leg.

## Payload contents

The bundled payload contains:

- The release's source snapshot without `.git`.
- Pinned CPython and uv, plus a ready Python dependency tree.
- Node.js, npm, supported managed tools, and prebuilt TUI/dashboard assets.
- A manifest, tool facts, the installed feature list, and build provenance.
- Generated CLI launchers from the archived project's script declarations.

`pm/lock.json` owns managed-tool pins. `pyproject.toml` and `uv.lock` own Python
requirements. Native staging uses `--all-extras`, subject to platform markers,
minus the extras `[tool.hermes] opt-in-extras` names (installed only when the
user selects them). This is broader than the source installer's extra named `all`.

The backend runs from app resources. Launchers execute the store interpreter
with the source and dependency paths; they do not boot through a relocated
venv executable. Startup can create user-state records and CLI links.
Provider calls, model downloads, and optional integration setup can still use
the network.

Git is a platform exception: Windows stages Git for Windows with Bash.
POSIX targets use system Git. A Mac without Command Line Tools can therefore
need them for Git-dependent operations.

User data remains outside the package. Optional additions use writable PM
storage and complete Python environment generations, not writes into the app.
See [Package management](../../website/docs/reference/package-management.md).

## Python runtime contract

The PM bundle builder records interpreter and dependency paths in the payload
manifest. `scripts/write-build-stamp.mjs` copies that runtime contract into the
desktop stamp. The desktop build embeds the stamp in Electron.
`electron/payload-backend.ts` reads `runtime.sitePackages` from this stamp.
It does not select a Python version or search for dependency directories.

The managed Semantier Windows x64 bundle also records `runtime.storeNode`
from the staged PM Node facts. The FileX supervisor runs its existing IPC
helper with that exact executable, an empty Node argument list and its scoped
environment. No extra Node installation or connection-specific runtime is
needed. The builder disables Electron RunAsNode, Node options and the Node
inspector for this bundle. It embeds the ASAR integrity header and restricts
application loading to ASAR before package signing. Keep the stock Electron
used to check native modules separate from this packaged executable. The
protected native launch owner still verifies the installed package, original
process and live signed scope independently.

Staging does not prove native startup or package replacement. Those checks
use the [bundled-update acceptance suite](../../tests/install/BUNDLED_UPDATES.md).
Acceptance requires a native run with the actual signed release artifacts.

The managed Windows x64 Python stage omits interpreter debug symbols
(`.pdb`) from the build-owned copy before PM records the final tool digest.
The source tool cache retains the symbols. Runtime DLLs, extension modules
and the original package locks are required. The local external-signing
route signs the whole MSIX and skips the inner binary pass. Preserve the
PM digest by making content selections before its final calculation.

The Windows batch-signing route refreshes tool digests after sanitization
and signing. Then `afterPack` compacts the packed copy's offline UV cache into one
`uv-cache/seed.zip`; every loose PE member is sanitized before archiving.
Prepared runtime caches remain loose and unchanged.
Cold Windows preparation first proves a full frozen all-extras environment
rebuild from the staged cache in a disposable writable repair workspace. A
missing runtime wheel or declared build tool fails before cache publication
and MSIX packing; qualified unchanged runtime caches reuse that check. The archive keeps all
lock-scoped wheels/metadata and passes ZIP integrity verification before loose
packed entries are removed. PM expands it on demand for offline environment
creation/repair; ordinary startup uses the shipped venv without expansion.
The macOS custom signer retains the builder's entitlements and file selection.
It refreshes digests after child signatures and before the outer app signature.
Unsigned macOS builds refresh them at the end of `afterPack`.
Do not refresh facts in `afterSign`: that changes resources covered by the signature.

## Local test build

To build the commit you have checked out, without a tag and without pushing:

```sh
scripts/build-bundle.sh            # macOS DMG/ZIP, Linux AppImage
```

```powershell
scripts\build-bundle.ps1           # Windows sideload MSIX
scripts\build-bundle.ps1 -Store    # Windows Store MSIX
```

The checkout must be clean, because the build packages `HEAD`. Both scripts pass
`--clean` to the driver. The driver removes the previous outputs only after it holds
the checkout lock, so a second run cannot delete a build that is still going. Output
goes to `apps/desktop/release/`.

Download caches remain under `.cache/desktop-inputs`, including private Windows
LOCALAPPDATA caches for Electron and Rust bootstrap tools. They never use Linux
native artifacts or the user's application state. The local distribution
controller (`scripts/build-windows-distribution.ps1`) accepts a standalone native
checkout (`repository` equals `worktree`), or an explicitly separate repository
and linked worktree. The Semantier WSL entry defaults to the standalone layout,
transferring exact committed source by local Git bundle. It rejects occupied
unowned, dirty or branch-attached build workspaces. It retains this workspace and
holds its exclusive lock across the full build. Only that serial path enables a
persistent prebuilt-wheel cache when compiler identity is incomplete: PM invokes
`uv cache clean` for cached PyPI source builds and local project packages before
reuse, preserving other downloads. Unknown source-cache layouts retain the
private partition fallback; direct/concurrent bundle callers retain their original
native-identity isolation. The Node/native toolchain fingerprint remains independent
of the shared Python download directory. Dependency locks and hash checks remain active. Output
cleaning does not require downloading every unchanged dependency again.

The scripts do not sign or notarize. They remove `AZURE_SIGN_*` (Windows) and the
`CSC_*`/`APPLE_*` signing variables (macOS, Linux) from the build, and restore your
Windows shell afterward. macOS can still sign nested binaries when it finds a
Developer ID in your keychain.

`-Store` allocates a local claim tag `rc.<N>-vX.Y.Z` (N starts at 900) for the
next patch after the newest published stable tag, and deletes it when the
build ends. The tag is never pushed. Each architecture builds on its own host.
`-Store` prints the claim timestamp as `HERMES_RELEASE_EPOCH=<n>`. To combine the
x64 and arm64 Store packages, copy both `Store-*.msix` files into one
`apps/desktop/release`, then run this on that host:

```powershell
$env:HERMES_RELEASE_EPOCH = '<n from the build>'
node scripts/bundle-store-msixbundle.mjs --tag vX.Y.Z
```

Use the epoch from ONE claim for both architectures. The tag is already deleted, so
without the epoch the bundle step finds no release timestamp. On Windows, use a
short checkout path such as `C:\hsb`.


### Local Windows build performance and evidence

Use the existing `scripts/deploy-ecs.ps1` controller for Semantier local
commit builds. It owns the selected version, exact Agent/Runtime parents,
run output, signature and installed acceptance. Resume the same failed run
through its documented continuation; do not reserve a substitute version
just to resume. Do not use a second packaging entry point or turn off Prod
checks to obtain a fast number.

The build driver records elapsed time and sampled process-tree resource metrics
per preparation/packaging stage in the selected run's
`diagnostics/runtime.jsonl`. RSS/private commit are simultaneous aggregate
sampled peaks (not a sum of per-process lifetime maxima); I/O is the observed
process-counter delta (general process I/O, not physical disk throughput)
and may miss short-lived workers. A null metric means
unavailable, not zero. Samples overlap for nested stages; do not sum them.
Keep the current build checkpoint and signed artifact receipts separately.
Windows private commit is not interchangeable with Linux RSS or available RAM.

In Windows `checkpoints.jsonl`, compare `operation.seconds` for source preparation
(`source-verified`), the signing copy including publisher and signature verification
(`signed`) and package installation (`installed`). The last two appear on
`milestone-timing` events. Match `operation.startedAt` in UTC to process-tree samples.
A reused checkpoint or forwarded signed package has no new operation time for
the skipped action. The outer `seconds` on release checkpoints measures the
interval since the previous checkpoint or the controller's initial clock start.
It can include preparation and verification outside the action.

The existing UV cache pruning authority is applied consistently at copy time:
only identifiable distributions excluded by the locked/runtime selection are
not copied. Reconcile changed source buckets, then retain the existing
post-copy prune as a safety check on the owned staging copy. Declared build requirements, unknown cache layouts and built
sdist wheels are retained. A cold preparation still proves the full frozen
offline environment rebuild; the shared source cache is never edited by this
optimization.

For an exact local Windows build, use the approved version ledger and output
with `scripts/deploy-ecs.ps1 -Commit <Agent SHA> -ExpectedRuntimeCommit <Runtime SHA> -LocalOnly -BuildMode Prod`.
Resume with the same `-Output`, `-VersionState`, commit and mode. Ordinary local
Prod commit builds and Prod `-BuildOnly` use one detached checkout under
`D:\repo\deliverables\work\desktop-native-x64\source`. The run keeps its own
checkpoints, packaging, acceptance evidence and version reservation. The
controller holds the run lock and the checkout lock until all use has ended.
A successful handoff records `RETAINED` and an idle owner in the checkout's
parent. A dirty, redirected, foreign or active checkout stops the transfer.
Resume an interrupted owner on its exact run before changing revisions.
Other modes keep their existing run-specific staging and retirement.

For an explicit `-LocalOnly -BuildMode Prod` install, add
`-LocalProfileBackup` when the output drive cannot also hold the full
profile. Check available space on both drives first. The independent
backup goes under the current user's Windows known folder at
`LocalApplicationData\SemantierAgent-ProfileBackups\<output run name>`.
The original output still holds the MSIX, profile inventory, receipt and
checkpoints. Existing backups stay in place. The normal transient-file
exclusions, SQLite snapshots and Prod verification still apply.

Use the same switch and output on resume. The checkpoint binds the backup
path to the run, profile, source and version and records the inventory hash.
A redirected, shared or overlapping path stops the run. Preserve any partial
backup without a completed checkpoint for review. Without this switch the
backup stays in the original deployment layout.

At a handoff Git checks out the exact detached revision while preserving the
absolute paths used by editable environments and npm workspace links. The
driver cleans prior application outputs, revalidates each prepared component
and refreshes source and bundled TUI helpers from the selected Git revision.
Native dependency reuse binds the checkout, target, Python and Node ABIs,
toolchain, feature selection, lockfiles and build recipes. The installed
Node tree includes lifecycle output and workspace links. During shared
renderer preparation the controller selects the cached Windows npm CLI at
the version in the pinned Agent's `pm/lock.json`. It restores the process
setting after the dependency driver exits. A missing or mismatched cache
stops preparation. The operator's React compiler cache has its own verified
destination and content keys.
Sealed Python and PM environments use private files, including all baked
bytecode. A missing toolchain identity prevents a hit. A stale prepared build
fails verification. Repeat preparation under the same reservation to rebuild
invalid dependencies. Verify the final source, package, signature, actual
installation, PTY and profile databases independently for every delivery.

Before starting a new local build, preflight free disk and memory and protect
the current installed version, in-flight run, and its recovery artifacts.
After a replacement is installed and accepted, retain only the latest
continuable local compile version; keep signed artifact/receipt evidence,
source history, and user/profile data. Use the controller's verified ownership
and retirement rules; do not delete arbitrary worktrees or shared input
caches. No retention policy may delete a still-needed recovery stage.

Qualification matrix for any additional cross-run reuse mechanism:

| Change or condition | Required behavior |
| --- | --- |
| Same dependency identity, different UI source | A demonstrated dependency hit only for relocatable or same-layout admitted inputs; fresh committed source, UI build and complete package/sign/acceptance |
| Lock, build recipe, distribution feature or toolchain/ABI change | Miss or independently qualified new key; no fallback to stale dependency bytes |
| Missing toolchain facts, receipt, member, digest or escaped link | Reject cache or safely cold-build; no unverified execution |
| Interrupted producer or competing producer | No partial publication; preserve usable recovery evidence, isolate or serialize only publication under its key |
| Same-version continuation | Exact reserved source, version and artifact identity; resume completed checkpoints after current validation |
| Prior unsupported absolute editable/workspace path | No relocation by guesswork; retain independent run binding |
| Signed distribution and installed acceptance | All existing normal gates remain unchanged |

Compare repeated cold and warm runs using the same exact workload and resource
conditions; record stage elapsed time, sample coverage, observed process I/O,
available memory and actual cache hit/miss reason. Do not claim a portable
fixture speedup as an end-to-end Windows result. Require a reused-vs-cold
composition equivalence check and negative identity/tamper cases before using
an additional shared dependency layer in a signed build.

## Complete native build

From a clean checkout whose `HEAD` equals the release tag, run:

```sh
python scripts/bundles/desktop.py --tag=vX.Y.Z
```

Replace `vX.Y.Z` with an actual immutable tag. Stable tags must match the
version in `pyproject.toml`. Canary tags use the release script's tag grammar.
Start with host Python 3.11+ and Git. Use `python3` if that is your host's command.
Preparation asks PM for the pinned Python, Node, npm and private installer;
preinstalling a separate Node/npm/uv toolchain is not required. Native dependency
builds still need the platform's compiler, SDK and libraries. Windows ARM64 uses
the shared Visual Studio/Clang/Rust/static OpenSSL preparation provider, which
can require Administrator permissions for missing system components. macOS
requires its native developer tools. This is not a hermetic host SDK.

The builder:

1. Admits the clean source revision and prepares managed tools in isolated build state.
2. Prepares the locked JS workspace union, icon environment, Electron-native bindings,
   packaging utilities, and the application/independent PM environments when selected.
3. Compiles icons and the selected TUI, dashboard and desktop products.
4. Assembles the PM payload, places JS assets, relocates links, and generates launchers.
5. Consumes the prepared Electron archive and utilities to package the current OS.

Use `--variant store` with a stable tag on Windows, or `--variant light` for the remote client.
Arguments after `--` go to the prepared wrapper, which rejects overrides of
the admitted target, tools, output and configuration. `electron-builder.config.cjs`
is the sole packaging configuration. The wrapper disables automatic publishing;
the release workflow owns uploads and channel promotion.

`pm bundle --out DIR --ref REF` stages the native runtime only.
`scripts/bundles/stage.py` also builds the TUI/dashboard unless both products
are supplied explicitly. Both generate launchers; neither creates an Electron installer.
The launcher stage checks the payload and records its relative launch paths.
The Electron build bakes these paths into its stamp. Desktop startup does not
inspect, create, or repair a PM payload. Non-bundled builds carry no placeholder payload.
See [shared bundle builds](../../docs/shared-bundle-builds.md) for Termux reuse.

### Prepare once, then build

CI and local builds share the same split interface:

```sh
python scripts/bundles/desktop.py --tag vX.Y.Z --variant bundled --prepare-only \
  --work "$PWD/.build/desktop-job" --cache "$PWD/.cache/desktop-inputs"
python scripts/bundles/desktop.py --prepared "$PWD/.build/desktop-job/prepared.json"
```

The displayed paths are the defaults. Use separate build-owned work/cache roots;
do not pre-create the work directory. `prepared.json` is published after every
provider succeeds and contains absolute paths for this job, not a portable cache.
After relocation or a source/lock/tool change, prepare again. Consumption rejects
missing or changed dependencies without repairing or downloading them. Stable
Windows builds can consume one preparation for `--variant bundled` and then
`--variant store`; light and commit preparations cannot switch to Store.

Release jobs restore candidates, prepare, save reusable inputs, and only then
build/sign. Job-local environments, credentials, products and signature results
are not dependency snapshot inputs. The signature cache retains its own lifetime.
Commit jobs request token-enforced read-only cache access; the conditional YAML
mode still needs GitHub acceptance (see the
[cache-policy caveat](../../docs/shared-bundle-builds.md#cache-ownership)). A
separate key or skipped save alone would not protect release caches. Archival remains an independent
prerequisite, and R2 upload credentials are not exposed to desktop preparation.

Strict consumption means no dependency acquisition, not offline signing.
Timestamp services, Azure signing, Apple notarization and publication remain
online operations. Validate unsigned packaging with dependency networking denied
on each target, then verify signed installers and launchers on their native hosts.

macOS packaging retains the caller's login `HOME` for keychain import and signing.
An explicit keychain path does not make Security.framework work under a scratch
home. Dependency preparation and product compilation still use the isolated home.
Hermes state and explicit dependency-cache paths remain build-owned during packaging.

## Commit-only builds

To preview a build for a pushed revision, run:

```sh
python scripts/release.py --build-commit REV --remote origin
```

The command fetches the remote and resolves `REV` to a full commit SHA.
It prints the dispatch command without changing local branches, tags, or releases.
Add `--publish` to dispatch that build. This flag does not publish a release
in commit-build mode.

Use repeatable `--bundle-env NAME=VALUE` options to bake non-secret runtime
defaults into the desktop app, for example:

```sh
python scripts/release.py --build-commit REV --remote fork --publish \
  --bundle-env HERMES_PREVIEW_FULL_CONNECTORS=1 \
  --bundle-env HERMES_DATA_DIR_SUFFIX=magic-test \
  --bundle-unset HERMES_HOME
```

These defaults run before Electron initializes its paths and are inherited by
local backend processes. Explicit runtime environment values win, including
empty values. Do not pass secrets: the values are visible in the workflow inputs
and packaged JavaScript. This option affects desktop bundles, not Termux.
The suffix is appended literally; include a leading hyphen if desired.
`--bundle-unset NAME` explicitly clears an inherited value at app launch, even
if the caller supplied it. Internally it sets the value to an empty string, not
an absent key. Clearing `HERMES_HOME` also disables the Windows registry fallback:
older installers saved that variable permanently, which otherwise takes priority
over the test suffix. It does not edit the registry or the existing install.
For full data-path isolation, also clear `HERMES_DESKTOP_USER_DATA_DIR` if that
machine uses an explicit Electron directory. Ordinary defaults still preserve
runtime overrides; `--bundle-env HERMES_HOME=` is a default, not a forced clear.

For local commit builds, `HERMES_BUNDLE_ENV_JSON` accepts a JSON object whose
string values are defaults and whose `null` values are explicit clears. For example,
`{"HERMES_HOME":null,"HERMES_DATA_DIR_SUFFIX":"magic-test"}`. Only
`HERMES_HOME`, `HERMES_DATA_DIR_SUFFIX`, `HERMES_DESKTOP_USER_DATA_DIR`,
`HERMES_SHARED_AUTH_DIR`, and `HERMES_PREVIEW_FULL_CONNECTORS` are accepted. Process-control variables such as `NODE_OPTIONS` and `PATH`
are rejected. These settings are not applied to the build runner itself.
Commit archive keys still use the SHA, so use a fresh commit for different
defaults: an existing artifact is never overwritten with different bytes.

The workflow must exist on the repository's default branch. Admission requires
a default-branch `workflow_dispatch` and repository write, maintain, or admin
permission for both the original actor and the actor who reruns it.
It rejects mixed tag, release-phase, channel-publication, and upgrade inputs.

Builder jobs check out the admitted SHA. Their artifacts and completion receipts
go to `releases/commit/FULL_SHA/`, separate from tag archives and update channels.
The run summary lists Windows sideload packages and their universal bundle, macOS DMG/ZIP
files, and the Termux package. Linux release legs remain disabled and are listed
as not built. Only receipt-listed artifacts that exist in storage get download
links. Missing receipts show the failed or incomplete leg.

Each commit build also writes a downloads page to
`releases/commit/<FULL_SHA>/index.html` on the R2 public origin; a tag run
writes its channel page instead (`releases/stable/index.html` or
`releases/canary/index.html`). Pages list only objects the build actually
staged, and a re-run of an older tag never replaces a newer channel page.
`release.py --build-commit` prints the commit page URL before dispatching.

Commit builds require the signing credentials used by their release legs.
They do not produce Store packages or submit to Partner Center. No GitHub
release, updater feed, or APT channel is changed.
An identical upload retry can succeed. Different bytes at an existing commit
object key fail rather than replace that object.

For a local native build, check out the exact SHA and run:

```sh
python scripts/bundles/desktop.py --commit=FULL_SHA --variant=bundled
```

The builder uses that commit's project version. Sideload MSIX versions append
`.0`. The shared MSIX version helper can derive Store versions from commit timestamps,
but this desktop preparation interface only admits Store packaging for stable tags.
Commit-built stamps disable automatic release-channel updates. Local command and transport tests do not
replace signed-package installation and update acceptance on each native host.

## Windows signing and App Installer

The signing jobs provide `AZURE_SIGN_ENDPOINT`, `AZURE_SIGN_ACCOUNT`,
`AZURE_SIGN_PROFILE`, `AZURE_SIGN_PUBLISHER`, and `AZURE_CLIENT_ID`, plus
Azure authentication. Do not pass publisher names through shell-split `-c`
arguments. Local unsigned builds are not release-acceptance artifacts.

The packaging hooks sanitize invalid PE certificate tables, then sign and
timestamp payload EXEs/DLLs. The product EXE receives its signature after
resource edits. `scripts/sign-msix.mjs` signs the sideload package envelope.
Store package envelopes remain unsigned for Partner Center to sign.

Unchanged payload files reuse verified signatures from
`${ELECTRON_BUILDER_CACHE}-payload-signatures`. The key binds input bytes,
Azure policy, signing tools, and timestamp policy. Filenames and release
versions do not determine identity. A hit must match executable content and
pass Authenticode publisher/timestamp checks. Invalid entries become misses.
The product EXE and package envelopes still receive fresh signatures.

The `before-build.mjs` hook generates MSIX extensions from payload launcher
names. One execution-alias extension carries the stable CLI aliases; separate
nonstable/channel applications preserve their own launchers. The normal package
does not register the optional Copilot hardware-key provider. Its Windows 10
22H2 manifest floor and actual Windows 10/11 compatibility gates are separate.

The release job combines only matching sideload packages from both architectures.
Store packages never enter the sideload bundle. It publishes bundle bytes before
the channel descriptor at `releases/win32/CHANNEL/CHANNEL.appinstaller`.
Light uses `releases/win32/light/CHANNEL/`.

Windows records the descriptor source at installation. The app checks that
registered source through WinRT and distinguishes an unknown result from no
update. Apply downloads the descriptor before teardown, then opens the local
`.appinstaller` file. It does not require the disabled `ms-appinstaller:` protocol.
The app registers a detached relaunch waiter before handoff.

The build stamp declares `updateMechanism`: `app-installer` for sideload bundles,
`microsoft-store` for Store builds, `electron-updater` for macOS packages, and
`self` for source-built apps. Settings shows Microsoft Store for a Store build.
The runtime does not infer Store ownership from Electron flags or carry a
second Store boolean. Windows Light declares `external` because it has no
bundled Python checker. Its OS-registered App Installer source still owns
automatic updates.

Store builds use `Windows.Services.Store.StoreContext` to check, download,
and request installation inside Hermes. The native consent UI attaches to the
current desktop window. Download finishes before backend shutdown; the existing
relaunch waiter is registered before the install request. Unknown checks,
cancellation and request failures do not count as successful updates. Native
acceptance requires a Store-acquired package or flight, not a sideloaded MSIX.

On Windows bundles, PM builds dependency generations on a verified writable
copy of the bundled Python in its user store. A venv's `Scripts\python.exe` is a
redirector outside the package. Windows refuses it (WinError 5) when it starts the
packaged interpreter, and uv runs that redirector during every lock, sync and
`pip check`. Hermes never runs a venv's own executables. The app and execution
aliases keep their signed bundled launchers, and children that need a
generation's packages start through `pm.environments.venv_command`: the bundled
Python with `-S` plus `pm/_venv_entry.py`, which attaches the generation's
site-packages. Processes started from the bundled Python keep package access to
the bundled git, rg and the PM worker. The new venv's generated console scripts
must not replace the launchers, and are kept off `PATH`.

Sideload stable versions are `X.Y.Z.0`. Canary revisions derive from elapsed
minutes after the stable baseline. The release script rejects ambiguous or
overflowing cuts. Store versions use `year.hour-of-year.second-of-hour.0` in UTC,
with the fourth component reserved for Microsoft. App semver and package
version are different facts. `scripts/msix-shared.mjs` owns these derivations.

## macOS signing and updates

`CSC_LINK` and `CSC_KEY_PASSWORD` supply the Developer ID identity.
The notarization hook accepts `APPLE_API_KEY`, `APPLE_API_KEY_ID`, and
`APPLE_API_ISSUER`, or a keychain profile. CI materializes the API key from
`APPLE_API_KEY_P8`.

The app and nested Mach-O binaries, including Chromium, must be signed before
notarization. The existing after-sign hook owns submission and stapling.
Publication checks signatures, the stapled ticket, and Gatekeeper assessment.
Unsigned local builds do not satisfy these gates.

Both DMG and ZIP artifacts are required by the release pipeline. The ZIP is
the update artifact, not an optional duplicate of the download DMG.
See [macOS bundle updates](../../docs/macos-bundle-updates.md) for feed validation
and native-event ordering.

### DMG detach diagnostics

The builder wrapper reports `[dmg-detach]` snapshots when dmgbuild cannot detach
its staging image. It runs `lsof` before the supplier retries or performs forced
cleanup. The snapshot identifies the mounted filesystem, backing image and
devices, then lists process names, PIDs, parent PIDs, users, descriptors and paths.

The queries use noninteractive `sudo` when available. Permission failures and
query timeouts are reported explicitly. Empty output does not prove that the
image has no holder. The shim does not stop processes or change detach results,
retry settings, signing or notarization. Explicit `CUSTOM_DMGBUILD_PATH`
overrides outside the prepared path are not an escape hatch for strict builds.
Prepared packaging supplies the admitted dmgbuild path to the diagnostics shim.
Changes to its preparation provider need native DMG/detach and
signing/notarization acceptance; a successful download is not native execution proof.

## Development, assets, and verification

Prepare and activate the [PM developer environment](../../website/docs/reference/package-management.md#developer-workflow)
first. Use Bash `source ./activate` or PowerShell `. .\activate.ps1`, and keep a
separate development home. Activation supplies the toolchain, not `node_modules`.

From the repository root:

```sh
npm ci
npm run dev --workspace apps/desktop
```

The Runtime-owned Desktop composition is source-selected and therefore the
same in WSL development and packaged Windows builds. Hermes package identity
(`product-identity.cjs`), Windows install/update identity, and the managed
runtime boundary remain separate. None of those selects the renderer shell;
local versus Cloud execution and Model Provider selection do not change it.
Keep existing packaging commands and identity inputs intact for compatibility.
Do not rebuild Windows to verify a shell change until actual WSL Electron
rendering and the effective `semantierUi` value pass.

For an ordinary package of that desktop build, use the workspace's
`dist:win`, `dist:mac`, `dist:linux`, or `pack` command. Those commands do not
replace the complete tagged build described above.

Icons are generated from `assets/nous-girl-*.svg` and `assets/backgrounds/`.
`node scripts/generate-icons.mjs` renders them with the Hermes runtime Python
(`HERMES_PYTHON`, else `python` on PATH); Pillow and resvg-py are core
dependencies. Generated PNG/ICO/ICNS files are not source assets.

[Stable release admission](../../docs/stable-releases.md) requires the full
pipeline, not just successful packaging. Native signed-package update tests
live in the [existing install/update family](../../tests/install/BUNDLED_UPDATES.md).
A helper test or unpacked-app smoke is not proof of native install, update,
or automatic relaunch. Historical receipts and current unresolved gates are
separate in [PM audit status](../../docs/pm-audit-status.md).
