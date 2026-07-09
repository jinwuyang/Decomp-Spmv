#ifndef CHECK_HPP
#define CHECK_HPP

#include <cstdlib>
#include <cstdio>
#include <cuda_runtime.h>
#include "return_codes.h"

#define CHECK_CUDA(func)                                                            \
{                                                                                   \
    cudaError_t status = (func);                                                    \
    if (status != cudaSuccess) {                                                    \
        fprintf(stderr, "CUDA API failed in file %s at line %d with error: %s (%d)\n",       \
               __FILE__, __LINE__, cudaGetErrorString(status), status);             \
        return RETURN_ERROR;                                                        \
    }                                                                               \
}

#define CHECK_CUSPARSE(func)                                                        \
{                                                                                   \
    cusparseStatus_t status = (func);                                               \
    if (status != CUSPARSE_STATUS_SUCCESS) {                                        \
        fprintf(stderr, "CUSPARSE API failed in file %s at line %d with error: %s (%d)\n",   \
               __FILE__, __LINE__, cusparseGetErrorString(status), status);         \
        return RETURN_ERROR;                                                        \
    }                                                                               \
}

#define CHECK_CALL(func)                                                            \
{                                                                                   \
    int status = (func);                                                            \
    if (status != 0) {                                                              \
        fprintf(stderr, "Function call failed in file %s at line %d with error: %d\n",       \
               __FILE__, __LINE__, status);                                         \
        return RETURN_ERROR;                                                        \
    }                                                                               \
}

#endif // CHECK_HPP