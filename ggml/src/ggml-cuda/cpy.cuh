#include "common.cuh"

#define CUDA_CPY_BLOCK_SIZE 64

// KV streaming (LLAMA_KV_STREAM): true for the per-device pinned-host streamed-KV buffer type. Defined in
//   ggml-cuda.cu; cpy.cu uses it to pick the memcpy direction for copies whose source is streamed KV.
bool ggml_backend_buft_is_cuda_kv_stream(ggml_backend_buffer_type_t buft);

void ggml_cuda_cpy(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1);

void ggml_cuda_dup(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
