@echo off
setlocal
if not defined NODE_API_INCLUDE exit /b 2
if not defined NODE_API_LIB exit /b 2
if not defined NODE_GYP_DELAY_HOOK exit /b 2
if not exist "%NODE_API_INCLUDE%\node_api.h" exit /b 2
if not exist "%NODE_API_LIB%" exit /b 2
if not exist "%NODE_GYP_DELAY_HOOK%" exit /b 2
midl /nologo /env x64 /robust /prefix client "c_" server "s_" native_protected_rpc.idl || exit /b 3
cl /nologo /EHsc /W4 /D_WIN32_WINNT=0x0A00 /LD native_protected_rpc_server.cpp native_protected_rpc_s.c /link Rpcrt4.lib /OUT:native_protected_rpc_server.dll || exit /b 4
cl /nologo /EHsc /W4 /D_WIN32_WINNT=0x0A00 /DNAPI_VERSION=8 /DHOST_BINARY=\"node.exe\" /I"%NODE_API_INCLUDE%" /LD native_protected_rpc_client.cpp native_protected_rpc_c.c "%NODE_GYP_DELAY_HOOK%" /link Rpcrt4.lib delayimp.lib "%NODE_API_LIB%" /DELAYLOAD:node.exe /OUT:native_protected_rpc_client.node || exit /b 5
exit /b 0
