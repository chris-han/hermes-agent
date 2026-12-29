// Stable Node-API addon, loaded only in the original Electron main process.
// No child process, renderer API, signer, registration or direct effect here.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <rpc.h>
#include <node_api.h>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "native_protected_rpc.h"

extern "C" void* __RPC_USER midl_user_allocate(size_t size) { return std::malloc(size); }
extern "C" void __RPC_USER midl_user_free(void* pointer) { std::free(pointer); }

struct ExchangeWork {
    napi_async_work work = nullptr;
    napi_deferred deferred = nullptr;
    std::wstring endpoint;
    std::vector<unsigned char> request;
    std::vector<unsigned char> response;
    DWORD status = ERROR_GEN_FAILURE;
};

static DWORD exchangeCall(handle_t binding, DWORD requestLength, unsigned char* request,
    DWORD capacity, DWORD* size, unsigned char* response) {
    DWORD result = ERROR_GEN_FAILURE;
    RpcTryExcept { result = c_Exchange(binding,requestLength,request,capacity,size,response); }
    RpcExcept(1) { result = RpcExceptionCode(); } RpcEndExcept
    return result;
}

static void execute(napi_env, void* raw) {
    auto* w = static_cast<ExchangeWork*>(raw);
    RPC_WSTR string = nullptr;
    handle_t binding = nullptr;
    auto rc = RpcStringBindingComposeW(nullptr,reinterpret_cast<RPC_WSTR>(const_cast<wchar_t*>(L"ncalrpc")),
        nullptr,reinterpret_cast<RPC_WSTR>(const_cast<wchar_t*>(w->endpoint.c_str())),nullptr,&string);
    if (rc == RPC_S_OK) { rc = RpcBindingFromStringBindingW(string,&binding); }
    if (string) { RpcStringFreeW(&string); }
    if (rc == RPC_S_OK) {
        rc = RpcBindingSetAuthInfoW(binding,nullptr,RPC_C_AUTHN_LEVEL_PKT_PRIVACY,RPC_C_AUTHN_WINNT,nullptr,RPC_C_AUTHZ_NONE);
    }
    DWORD size = 0;
    if (rc == RPC_S_OK) {
        w->response.resize(65536);
        rc = exchangeCall(binding,static_cast<DWORD>(w->request.size()),w->request.data(),
                          static_cast<DWORD>(w->response.size()),&size,w->response.data());
    }
    if (binding) { RpcBindingFree(&binding); }
    if (rc == RPC_S_OK && size <= w->response.size()) { w->response.resize(size); w->status = ERROR_SUCCESS; }
    else { w->response.clear(); w->status = rc ? rc : ERROR_INVALID_DATA; }
}

static void complete(napi_env env,napi_status status,void* raw) {
    auto* w = static_cast<ExchangeWork*>(raw);
    napi_value result;
    if (status == napi_ok && w->status == ERROR_SUCCESS &&
        napi_create_buffer_copy(env,w->response.size(),w->response.data(),nullptr,&result) == napi_ok) {
        napi_resolve_deferred(env,w->deferred,result);
    } else {
        napi_value message, error;
        if (napi_create_string_utf8(env,"Protected native RPC unavailable",NAPI_AUTO_LENGTH,&message) == napi_ok &&
            napi_create_error(env,nullptr,message,&error) == napi_ok) { napi_reject_deferred(env,w->deferred,error); }
    }
    napi_delete_async_work(env,w->work);
    // Request/response are private control data; never log them.
    if (!w->request.empty()) SecureZeroMemory(w->request.data(),w->request.size());
    if (!w->response.empty()) SecureZeroMemory(w->response.data(),w->response.size());
    delete w;
}

static napi_value exchange(napi_env env,napi_callback_info info) {
    size_t argc=2;
    napi_value args[2];
    if (napi_get_cb_info(env,info,&argc,args,nullptr,nullptr) != napi_ok || argc != 2) {
        napi_throw_type_error(env,nullptr,"Protected native RPC arguments invalid"); return nullptr;
    }
    size_t chars=0, read=0, bytes=0;
    void* buffer=nullptr;
    bool isBuffer=false;
    if (napi_get_value_string_utf16(env,args[0],nullptr,0,&chars) != napi_ok || chars<14 || chars>53 ||
        napi_is_buffer(env,args[1],&isBuffer) != napi_ok || !isBuffer ||
        napi_get_buffer_info(env,args[1],&buffer,&bytes) != napi_ok || !bytes || bytes>65536) {
        napi_throw_type_error(env,nullptr,"Protected native RPC arguments invalid"); return nullptr;
    }
    std::vector<char16_t> endpoint(chars+1);
    if (napi_get_value_string_utf16(env,args[0],endpoint.data(),endpoint.size(),&read) != napi_ok || read != chars) {
        napi_throw_type_error(env,nullptr,"Protected native RPC endpoint invalid"); return nullptr;
    }
    std::wstring name(endpoint.begin(),endpoint.begin()+chars);
    if (name.rfind(L"st-protected-",0) != 0 ||
        name.find_first_not_of(L"abcdefghijklmnopqrstuvwxyz0123456789-") != std::wstring::npos) {
        napi_throw_type_error(env,nullptr,"Protected native RPC endpoint invalid"); return nullptr;
    }
    auto* w = new ExchangeWork;
    w->endpoint = name;
    const auto* start = static_cast<const unsigned char*>(buffer);
    w->request.assign(start,start+bytes);
    napi_value promise,resource;
    if (napi_create_promise(env,&w->deferred,&promise) != napi_ok ||
        napi_create_string_utf8(env,"nativeProtectedRpc",NAPI_AUTO_LENGTH,&resource) != napi_ok ||
        napi_create_async_work(env,nullptr,resource,execute,complete,w,&w->work) != napi_ok ||
        napi_queue_async_work(env,w->work) != napi_ok) {
        if (w->work) napi_delete_async_work(env,w->work);
        delete w;
        napi_throw_error(env,nullptr,"Protected native RPC unavailable"); return nullptr;
    }
    return promise;
}

NAPI_MODULE_INIT() {
    napi_value call;
    if (napi_create_function(env,"exchange",NAPI_AUTO_LENGTH,exchange,nullptr,&call) != napi_ok ||
        napi_set_named_property(env,exports,"exchange",call) != napi_ok) { return nullptr; }
    return exports;
}
