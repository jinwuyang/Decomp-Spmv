#ifndef CONFIGURATION_HPP
#define CONFIGURATION_HPP

#include "configuration.h"

#define INDEX_T CUSPARSE_INDEX_32I

#if PRECISION == 32
#define VALUE_T CUDA_R_32F
#elif PRECISION == 64
#define VALUE_T CUDA_R_64F
#else
#error "Please define either PRECISION=32 or PRECISION=64"
#endif

#endif // CONFIGURATION_HPP