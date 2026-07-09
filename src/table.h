#ifndef TABLE_H
#define TABLE_H

#include <cstdint>

#include "CUDA/platform.h"
#include "configuration.h"

typedef word_t decoding_table_digit_base_payload_entry_t;
typedef uint32_t decoding_table_digit_base_entry_t; // TODO: this hsould be int16

#define DECODING_TABLE_SIZE 4096
#define MAX_RETURNED_DBASE 0xFFU
#define MAX_PAYLOAD 0xFFFFU

template <typename entry_t>
using decoding_table_t = entry_t[DECODING_TABLE_SIZE];

#endif // TABLE_H