#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include "aclnn_aes_ctr_decrypt.h"
#include <cstdint>

#define ACL_CHECK(expr)                          \
    do {                                         \
        aclnnStatus _ret = (expr);               \
        TORCH_CHECK(_ret == ACL_SUCCESS,          \
            "ACL error: ", _ret, " at ",         \
            __FILE__, ":", __LINE__);             \
    } while (0)

#define ACL_RT_CHECK(expr)                       \
    do {                                         \
        aclError _ret = (expr);                  \
        TORCH_CHECK(_ret == ACL_SUCCESS,          \
            "ACL runtime error: ", _ret, " at ", \
            __FILE__, ":", __LINE__);             \
    } while (0)

static aclDataType toAclDataType(at::ScalarType dtype) {
    switch (dtype) {
        case at::ScalarType::Byte: return ACL_UINT8;
        case at::ScalarType::Char: return ACL_INT8;
        case at::ScalarType::Int:  return ACL_INT32;
        case at::ScalarType::Long: return ACL_INT64;
        case at::ScalarType::Half: return ACL_FLOAT16;
        case at::ScalarType::Float: return ACL_FLOAT;
        default: TORCH_CHECK(false, "unsupported dtype: ", dtype);
    }
}

static aclTensor* wrapTensor(const at::Tensor& t) {
    auto sizes = t.sizes();
    auto ndim = sizes.size();
    return aclCreateTensor(
        sizes.data(), ndim, toAclDataType(t.scalar_type()),
        nullptr, 0, ACL_FORMAT_ND,
        sizes.data(), ndim, t.data_ptr());
}

// Launch aclnnAesCtrDecrypt on the current NPU stream without host sync.
// Workspace must stay alive until the stream op completes.
static void launch_aes_ctr_decrypt(
    const at::Tensor& cyphertext,
    const at::Tensor& key,
    const at::Tensor& out,
    void* workspace,
    uint64_t workspaceSize) {
    aclTensor* cAcl = wrapTensor(cyphertext);
    aclTensor* kAcl = wrapTensor(key);
    aclTensor* oAcl = wrapTensor(out);

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    size_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    ACL_CHECK(aclnnAesCtrDecryptGetWorkspaceSize(cAcl, kAcl, oAcl, &wsSize, &executor));
    TORCH_CHECK(workspaceSize >= wsSize,
                "workspace too small: need ", wsSize, " bytes, got ", workspaceSize);

    ACL_CHECK(aclnnAesCtrDecrypt(workspace, wsSize, executor, stream));
    aclDestroyAclOpExecutor(executor);

    aclDestroyTensor(cAcl);
    aclDestroyTensor(kAcl);
    aclDestroyTensor(oAcl);
}

static int64_t query_aes_ctr_workspace_size(
    const at::Tensor& cyphertext,
    const at::Tensor& key,
    const at::Tensor& out) {
    aclTensor* cAcl = wrapTensor(cyphertext);
    aclTensor* kAcl = wrapTensor(key);
    aclTensor* oAcl = wrapTensor(out);

    size_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    ACL_CHECK(aclnnAesCtrDecryptGetWorkspaceSize(cAcl, kAcl, oAcl, &wsSize, &executor));
    aclDestroyAclOpExecutor(executor);

    aclDestroyTensor(cAcl);
    aclDestroyTensor(kAcl);
    aclDestroyTensor(oAcl);
    return static_cast<int64_t>(wsSize);
}

at::Tensor npu_aes_ctr_decrypt_kernel(const at::Tensor& cyphertext, const at::Tensor& key) {
    TORCH_CHECK(cyphertext.device().type() == c10::DeviceType::PrivateUse1,
                "cyphertext must be on NPU");
    TORCH_CHECK(key.device().type() == c10::DeviceType::PrivateUse1,
                "key must be on NPU");

    at::Tensor out = at::empty_like(cyphertext, c10::DeviceType::PrivateUse1);

    aclTensor* cAcl = wrapTensor(cyphertext);
    aclTensor* kAcl = wrapTensor(key);
    aclTensor* oAcl = wrapTensor(out);

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    size_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    ACL_CHECK(aclnnAesCtrDecryptGetWorkspaceSize(cAcl, kAcl, oAcl, &wsSize, &executor));

    void* ws = nullptr;
    if (wsSize > 0) {
        ACL_RT_CHECK(aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    ACL_CHECK(aclnnAesCtrDecrypt(ws, wsSize, executor, stream));
    ACL_RT_CHECK(aclrtSynchronizeStream(stream));

    aclDestroyAclOpExecutor(executor);
    if (ws) aclrtFree(ws);
    aclDestroyTensor(cAcl);
    aclDestroyTensor(kAcl);
    aclDestroyTensor(oAcl);

    return out;
}

// Async out-of-place API: enqueues AES-CTR on current NPU stream, no host sync.
// Caller must keep `out` and `workspace` alive until the stream completes.
void npu_aes_ctr_decrypt_out_async_kernel(
    const at::Tensor& cyphertext,
    const at::Tensor& key,
    const at::Tensor& out,
    const at::Tensor& workspace) {
    TORCH_CHECK(cyphertext.device().type() == c10::DeviceType::PrivateUse1,
                "cyphertext must be on NPU");
    TORCH_CHECK(key.device().type() == c10::DeviceType::PrivateUse1,
                "key must be on NPU");
    TORCH_CHECK(out.device() == cyphertext.device(),
                "out must be on same NPU device as cyphertext");
    TORCH_CHECK(out.sizes() == cyphertext.sizes(),
                "out must have same shape as cyphertext");
    TORCH_CHECK(out.scalar_type() == cyphertext.scalar_type(),
                "out must have same dtype as cyphertext");
    TORCH_CHECK(workspace.device() == cyphertext.device(),
                "workspace must be on same NPU device as cyphertext");
    TORCH_CHECK(workspace.scalar_type() == at::ScalarType::Byte,
                "workspace must be uint8 tensor");
    TORCH_CHECK(cyphertext.is_contiguous(), "cyphertext must be contiguous");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous");

    launch_aes_ctr_decrypt(
        cyphertext,
        key,
        out,
        workspace.numel() > 0 ? workspace.data_ptr() : nullptr,
        static_cast<uint64_t>(workspace.numel()));
}

int64_t npu_aes_ctr_workspace_size_kernel(
    const at::Tensor& cyphertext,
    const at::Tensor& key,
    const at::Tensor& out) {
    TORCH_CHECK(cyphertext.device().type() == c10::DeviceType::PrivateUse1,
                "cyphertext must be on NPU");
    TORCH_CHECK(key.device().type() == c10::DeviceType::PrivateUse1,
                "key must be on NPU");
    TORCH_CHECK(out.device() == cyphertext.device(),
                "out must be on same NPU device as cyphertext");
    TORCH_CHECK(out.sizes() == cyphertext.sizes(),
                "out must have same shape as cyphertext");
    TORCH_CHECK(out.scalar_type() == cyphertext.scalar_type(),
                "out must have same dtype as cyphertext");
    TORCH_CHECK(cyphertext.is_contiguous(), "cyphertext must be contiguous");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
    return query_aes_ctr_workspace_size(cyphertext, key, out);
}

// Async D2H copy on the current NPU stream. Requires destination host memory
// registered with ACL (e.g. aclrtMallocHost / aclrtHostRegister, as used by
// LMCache MixedMemoryAllocator). No host sync.
void npu_memcpy_d2h_async_kernel(
    const at::Tensor& dst_cpu,
    const at::Tensor& src_npu) {
    TORCH_CHECK(dst_cpu.device().is_cpu(), "dst must be a CPU tensor");
    TORCH_CHECK(src_npu.device().type() == c10::DeviceType::PrivateUse1,
                "src must be an NPU tensor");
    TORCH_CHECK(dst_cpu.is_contiguous(), "dst must be contiguous");
    TORCH_CHECK(src_npu.is_contiguous(), "src must be contiguous");
    const size_t srcBytes =
        static_cast<size_t>(src_npu.numel()) * src_npu.element_size();
    const size_t dstBytes =
        static_cast<size_t>(dst_cpu.numel()) * dst_cpu.element_size();
    TORCH_CHECK(dstBytes >= srcBytes,
                "dst is too small: need ", srcBytes, " bytes, got ", dstBytes);
    if (srcBytes == 0) {
        return;
    }
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    ACL_RT_CHECK(aclrtMemcpyAsync(
        dst_cpu.data_ptr(),
        dstBytes,
        src_npu.data_ptr(),
        srcBytes,
        ACL_MEMCPY_DEVICE_TO_HOST,
        stream));
}

TORCH_LIBRARY(aes_ctr, m) {
    m.def("decrypt(Tensor cyphertext, Tensor key) -> Tensor");
    m.impl("decrypt", npu_aes_ctr_decrypt_kernel);
    m.def("decrypt_out_async(Tensor cyphertext, Tensor key, Tensor out, Tensor workspace) -> ()");
    m.impl("decrypt_out_async", npu_aes_ctr_decrypt_out_async_kernel);
    m.def("workspace_size(Tensor cyphertext, Tensor key, Tensor out) -> int");
    m.impl("workspace_size", npu_aes_ctr_workspace_size_kernel);
    m.def("memcpy_d2h_async(Tensor dst_cpu, Tensor src_npu) -> ()");
    m.impl("memcpy_d2h_async", npu_memcpy_d2h_async_kernel);
}
