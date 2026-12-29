# Generic native-only local RPC transport (source candidate)

The Gateway DLL is process-local, uses the incumbent retained process object,
and observes the actual ncalrpc caller on every call. Node-API client is loaded
in the actual Electron main, not a subprocess. The ABI carries bounded control
messages only; signed Workspace identity, installed release, original-window
registration, gesture and Work receipt remain incumbent Runtime owners.

No callback IDL, external endpoint, socket fallback, registration authority,
provider, raw credential tool, or second service is implemented here. The
trusted native owner supplies the Python dispatch callback and must cancel its
pending proof operations before unregistering only this auto-listen interface.
The Node addon uses an asynchronous worker thread (same original process PID),
and does not expose its exchange function to renderer/preload/plugin tools.

Use existing x64 MSVC/Windows SDK MIDL and pinned Electron 40.10.2 Node-API
headers/import library from the established build input owner. The official
Electron v40.10.2 headers and win-x64 node.lib checksums are verified from the
release header CDN; the Windows build uses the standard node-gyp delay-load
hook, passed as NODE_GYP_DELAY_HOOK (existing node-gyp 12.4.0 SHA256
 b339840a98e7ad5106384473d94bde68dd3e8d34028dad64f09e5a6453bf8422).
Do not substitute an unpinned Node ABI or arbitrary build assets. Source is NOT a qualified package; no
Marketplace release or production effect is enabled by these files.
