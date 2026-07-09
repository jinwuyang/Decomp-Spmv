#include <cuda_runtime.h>
#include <unistd.h>   // usleep
#include <cstdio>

class CudaContext {
public:
    CudaContext() {
        cudaError_t status;
        while ((status = cudaFree(0)) != cudaSuccess) {
            fprintf(stderr, "Warning: cudaFree(0) failed while creating CUDA context: %s (%d). Resetting device.\n",
                    cudaGetErrorString(status), status);
            cudaGetLastError(); // clear error
            cudaDeviceReset();
            usleep(1e5);     // 1e5 microseconds
        }
    }

    // Non-copyable (owning a global CUDA context)
    CudaContext(const CudaContext&) = delete;
    CudaContext& operator=(const CudaContext&) = delete;

    CudaContext(CudaContext&&) = default;
    CudaContext& operator=(CudaContext&&) = default;

    ~CudaContext() noexcept {
        cudaError_t status = cudaDeviceReset();
        if (status != cudaSuccess) {
            fprintf(stderr, "Warning: cudaDeviceReset failed in CudaContext destructor: %s (%d).\n",
                    cudaGetErrorString(status), status);
            cudaGetLastError();
        }
    }
};
