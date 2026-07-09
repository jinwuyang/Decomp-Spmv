#include "utils.h"
#include "check.hpp"
#include "return_codes.h"
#include <iostream>
 
int check_free_memory(size_t required_memory) {
    size_t free_mem;
    size_t total_mem;
    CHECK_CUDA(cudaMemGetInfo(&free_mem, &total_mem));
    if (required_memory > free_mem) {
        std::cerr << "Error: Not enough free GPU memory. Required: " << required_memory / (1 << 20) << " MiB, available: " << free_mem / (1 << 20) << " MiB." << std::endl;
        return RETURN_ERROR;
    }
    return 0;
}