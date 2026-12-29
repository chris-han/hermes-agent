// Generic, in-process Windows Gateway transport. Not a second service or grant.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <rpc.h>
#include <rpcasync.h>
#include <cstdlib>
#include <cstdint>
#include <mutex>
#include "native_protected_rpc.h"

using Dispatch = DWORD (WINAPI*)(const unsigned char*, DWORD, unsigned char*, DWORD, DWORD*);
using CompareHandles = BOOL (WINAPI*)(HANDLE, HANDLE);
static std::mutex ownerLock;
static HANDLE originalProcess = nullptr;
static Dispatch ownerDispatch = nullptr;
static bool openForCall = false;

extern "C" void* __RPC_USER midl_user_allocate(size_t size) { return std::malloc(size); }
extern "C" void __RPC_USER midl_user_free(void* pointer) { std::free(pointer); }

static bool exactActiveCaller(handle_t binding, HANDLE original) {
    RPC_CALL_ATTRIBUTES_V2_W attributes{};
    attributes.Version = 2;
    attributes.Flags = RPC_QUERY_CLIENT_PID | RPC_QUERY_IS_CLIENT_LOCAL;
    if (RpcServerInqCallAttributesW(binding, &attributes) != RPC_S_OK ||
        attributes.ProtocolSequence != RPC_PROTSEQ_LRPC || attributes.IsClientLocal != rcclLocal ||
        attributes.NullSession || attributes.KernelModeCaller ||
        attributes.AuthenticationLevel < RPC_C_AUTHN_LEVEL_PKT_INTEGRITY || !attributes.ClientPID) {
        return false;
    }
    const ULONG_PTR raw = reinterpret_cast<ULONG_PTR>(attributes.ClientPID);
    if (!raw || raw > MAXDWORD || WaitForSingleObject(original, 0) != WAIT_TIMEOUT ||
        GetProcessId(original) != static_cast<DWORD>(raw)) { return false; }
    HANDLE observed = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, static_cast<DWORD>(raw));
    if (!observed) { return false; }
    const auto compare = reinterpret_cast<CompareHandles>(
        GetProcAddress(GetModuleHandleW(L"KernelBase.dll"), "CompareObjectHandles"));
    const bool current = compare && compare(original, observed) &&
        WaitForSingleObject(original, 0) == WAIT_TIMEOUT && WaitForSingleObject(observed, 0) == WAIT_TIMEOUT;
    CloseHandle(observed);
    return current;
}

extern "C" unsigned long s_Exchange(handle_t binding, unsigned long requestLength,
    unsigned char* request, unsigned long responseCapacity, unsigned long* responseLength,
    unsigned char* response) {
    *responseLength = 0;
    if (!request || !response || !requestLength || requestLength > 65536 ||
        !responseCapacity || responseCapacity > 65536) { return ERROR_INVALID_PARAMETER; }
    Dispatch dispatch = nullptr;
    HANDLE original = nullptr;
    {
        std::lock_guard<std::mutex> lock(ownerLock);
        if (!openForCall || !ownerDispatch || !originalProcess) { return ERROR_ACCESS_DENIED; }
        original = originalProcess;
        dispatch = ownerDispatch;
    }
    // Per-call, not cached connection-opener identity. The trusted Python owner
    // independently checks signed actor, exact registration, selection and Work.
    if (!exactActiveCaller(binding, original)) { return ERROR_ACCESS_DENIED; }
    DWORD size = 0;
    const DWORD result = dispatch(request, requestLength, response, responseCapacity, &size);
    if (result || size > responseCapacity) { return result ? result : ERROR_INSUFFICIENT_BUFFER; }
    *responseLength = size;
    return ERROR_SUCCESS;
}

extern "C" __declspec(dllexport) DWORD WINAPI native_rpc_start(HANDLE original, const wchar_t* endpoint,
    Dispatch dispatch) {
    if (!original || !endpoint || !dispatch || wcsncmp(endpoint,L"st-protected-",13) != 0 ||
        wcslen(endpoint) > 53 || WaitForSingleObject(original,0) != WAIT_TIMEOUT) { return ERROR_INVALID_PARAMETER; }
    {
        std::lock_guard<std::mutex> lock(ownerLock);
        if (ownerDispatch || originalProcess || openForCall) { return ERROR_ALREADY_EXISTS; }
        if (!DuplicateHandle(GetCurrentProcess(),original,GetCurrentProcess(),&originalProcess,
                             PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE,FALSE,0)) { return GetLastError(); }
        ownerDispatch = dispatch;
        openForCall = true;
    }
    auto rc = RpcServerUseProtseqEpW(reinterpret_cast<RPC_WSTR>(const_cast<wchar_t*>(L"ncalrpc")), 8,
        reinterpret_cast<RPC_WSTR>(const_cast<wchar_t*>(endpoint)), nullptr);
    if (rc == RPC_S_OK) { rc = RpcServerRegisterAuthInfoW(nullptr,RPC_C_AUTHN_WINNT,nullptr,nullptr); }
    if (rc == RPC_S_OK) {
        // Interface-owned autolisten never stops the incumbent Gateway's other IPC.
        rc = RpcServerRegisterIfEx(s_NativeProtectedRpc_v1_0_s_ifspec,nullptr,nullptr,
            RPC_IF_ALLOW_LOCAL_ONLY | RPC_IF_ALLOW_SECURE_ONLY | RPC_IF_AUTOLISTEN, 8, nullptr);
    }
    if (rc != RPC_S_OK) {
        std::lock_guard<std::mutex> lock(ownerLock);
        openForCall = false; ownerDispatch = nullptr;
        CloseHandle(originalProcess); originalProcess = nullptr;
    }
    return rc;
}

extern "C" __declspec(dllexport) DWORD WINAPI native_rpc_stop() {
    {
        std::lock_guard<std::mutex> lock(ownerLock);
        if (!originalProcess) { return ERROR_SUCCESS; }
        openForCall = false;
    }
    // The trusted Gateway owner must cancel its pending operations first.
    // Remove only our interface; wait for the short active exchanges.
    const auto rc = RpcServerUnregisterIf(s_NativeProtectedRpc_v1_0_s_ifspec,nullptr,TRUE);
    if (rc != RPC_S_OK) { return rc; }
    std::lock_guard<std::mutex> lock(ownerLock);
    ownerDispatch = nullptr; CloseHandle(originalProcess); originalProcess = nullptr;
    return ERROR_SUCCESS;
}
