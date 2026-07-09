#ifndef CONFIGURATION_H
#define CONFIGURATION_H

#include <cstdint>

typedef uint32_t index_t; // TODO: this should be int to be consistent with CUSPARSE (which is stupiud for an index), changing does avoid compilation
typedef index_t delta_t;

#if PRECISION == 32
typedef float value_t;
#elif PRECISION == 64
typedef double value_t;
#else
#error "Please define either PRECISION=32 or PRECISION=64"
#endif

#endif // CONFIGURATION_H
