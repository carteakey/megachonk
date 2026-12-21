#ifndef CHONK_DUAL_PIPE_COLD_EXEC_CUH
#define CHONK_DUAL_PIPE_COLD_EXEC_CUH
#include <cuda_runtime.h>
#include <cstddef>

namespace chonk_pipe {
// One writer per output. mapped is the device alias of CPU-written pinned memory.
__global__ void chonk_add_cpu_partial_kernel(float *__restrict__ out,
        const float *__restrict__ mapped, size_t n) {
    for (size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(blockDim.x)*gridDim.x)
        out[i]+=mapped[i];
}

struct Transfer {
    const void *pinned;
    void *slot;
    size_t bytes;
};
// The caller supplies stable, non-overlapping slots and already-pinned packed weights.
// submit queues weighted GPU contributions on stream, ordered after all copies.
// cpu writes the host alias synchronously. Retain all buffers through stream completion.
template<class Schedule,class Lookup,class Submit,class Cpu>
cudaError_t dual_pipe(const Schedule& plan,Lookup lookup,Submit submit,Cpu cpu,
        float *out,const float *mapped,size_t n,cudaStream_t stream) {
    if (!n) return cudaSuccess;
    if (!out || (!plan.cpu.empty() && !mapped)) return cudaErrorInvalidValue;
    for (int id:plan.gpu) {
        for (Transfer t:lookup(id)) {
            cudaError_t err=cudaMemcpyAsync(t.slot,t.pinned,t.bytes,cudaMemcpyHostToDevice,stream);
            if (err!=cudaSuccess) return err;
        }
    }
    if (!plan.gpu.empty()) {
        cudaError_t err=submit(plan.gpu,out,stream);
        if (err!=cudaSuccess) return err;
    }
    if (!plan.cpu.empty()) {
        cpu(plan.cpu);
        const unsigned blocks=n>65535u*256u ? 65535u : unsigned((n+255)/256);
        chonk_add_cpu_partial_kernel<<<blocks,256,0,stream>>>(out,mapped,n);
        return cudaGetLastError();
    }
    return cudaSuccess;
}
} // namespace chonk_pipe
#endif

