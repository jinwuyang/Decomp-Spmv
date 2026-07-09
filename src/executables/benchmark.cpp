#include <cusparse_v2.h>
#include <vector>
#include <iostream>
#include <cassert>
#include <random>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fast_matrix_market/fast_matrix_market.hpp>
#include <functional>
#include <fstream>
#include <future>
#include <iomanip>
#include <limits>
#include <cmath>
#include <mutex>
#include <set>
#include <sstream>
#include <string>

#include "matrix/matrix_market.hpp"
#include "matrix/matrix_helpers.hpp"
#include "matrix/matrix_loader.hpp"
#include "benchmark_runtime.hpp"
#include "CUSPARSE/cusparse.hpp"
#include "check.hpp"
#include "CSR-dtANS/dtANS_matrix.hpp"
#include "CSR-dtANS/rank8_matrix.hpp"
#include "CSR-dtANS/rank_block_row_matrix.hpp"
#include "CSR-dtANS/rank_fixed_matrix.hpp"
#include "CSR-dtANS/rank_row_delta_matrix.hpp"
#include "CSR-dtANS/rank_sell_matrix.hpp"
#include "CSR-dtANS/rank_warp_row_matrix.hpp"
#include "CSR-dtANS/simple_csr_matrix.hpp"
#include "CSR-dtANS/kernel/dtANS_kernel_MV.hpp"
#include "CSR-dtANS/kernel/block_thread_config.hpp"
#include "CSR-dtANS/kernel/rank_block_row_kernel_MV.hpp"
#include "CSR-dtANS/kernel/rank8_kernel_MV.hpp"
#include "CSR-dtANS/kernel/rank_fixed_kernel_MV.hpp"
#include "CSR-dtANS/kernel/rank_reg_kernel_MV.hpp"
#include "CSR-dtANS/kernel/rank_row_delta_kernel_MV.hpp"
#include "CSR-dtANS/kernel/rank_sell_kernel_MV.hpp"
#include "CSR-dtANS/kernel/rank_warp_row_kernel_MV.hpp"
#include "CSR-dtANS/kernel/simple_csr_kernel_MV.hpp"
#include "CUDA/cuda_helpers.hpp"
#include "CUDA/cuda_context.hpp"

#include "return_codes.h"
#include "utils.h"
#include "timing_context.hpp"

#define PREPARE_CUSPARSE                                               \
    cusparseDnVecDescr_t vec_desc, res_desc, scratch_res_desc;         \
    CHECK_CALL(copy_cusparse_vector_to_device(vec_desc, vec));         \
    CHECK_CALL(copy_cusparse_vector_to_device(res_desc, res));         \
    CHECK_CALL(copy_cusparse_vector_to_device(scratch_res_desc, res)); \
                                                                       \
    cusparseHandle_t handle;                                           \
    CHECK_CUSPARSE(cusparseCreate(&handle));                           \
                                                                       \
    CHECK_CUDA(cudaDeviceSynchronize());                            \

#define FINISH_CUSPARSE                                             \
    CHECK_CUDA(cudaDeviceSynchronize());                            \
                                                                    \
    CHECK_CALL(destroy_cusparse_vector(vec_desc));                  \
    CHECK_CALL(destroy_cusparse_vector(res_desc));                  \
    CHECK_CALL(destroy_cusparse_vector(scratch_res_desc));          \
    CHECK_CUSPARSE(cusparseDestroy(handle));                    \

#define TO_CLOSEST_MULTIPLE_OF(x, y) ((((x) + (y) - 1) / (y)) * (y))

namespace fs = std::filesystem;

using steady_clock_t = std::chrono::steady_clock;

double elapsed_seconds(const steady_clock_t::time_point start) {
    return std::chrono::duration<double>(steady_clock_t::now() - start).count();
}

void set_benchmark_cutoff_min(
    const bool outer_enabled,
    const double outer_seconds,
    const bool local_enabled,
    const double local_seconds
) {
    double cutoff_seconds = std::numeric_limits<double>::infinity();
    bool has_cutoff = false;
    if (outer_enabled && outer_seconds > 0.0) {
        cutoff_seconds = std::min(cutoff_seconds, outer_seconds);
        has_cutoff = true;
    }
    if (local_enabled && local_seconds > 0.0) {
        cutoff_seconds = std::min(cutoff_seconds, local_seconds);
        has_cutoff = true;
    }
    if (has_cutoff) {
        benchmark_runtime_set_cutoff_seconds(cutoff_seconds);
    } else {
        benchmark_runtime_clear_cutoff();
    }
}

int available_cuda_device_count() {
    int device_count = 0;
    cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess || device_count <= 0) {
        cudaGetLastError();
        std::cerr << "Warning: failed to query CUDA device count; falling back to 1 worker." << std::endl;
        return 1;
    }
    return device_count;
}

bool parse_size_t_arg(const std::string& text, size_t& value) {
    if (text.empty()) return false;
    size_t parsed = 0;
    for (const char ch : text) {
        if (!std::isdigit((unsigned char)ch)) return false;
        parsed = parsed * 10 + (size_t)(ch - '0');
    }
    value = parsed;
    return true;
}

bool parse_cuda_device_list(const std::string& text, std::vector<int>& devices) {
    if (text.empty()) return false;
    devices.clear();
    std::set<int> seen;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t end = text.find(',', pos);
        if (end == std::string::npos) end = text.size();
        const std::string token = text.substr(pos, end - pos);
        size_t parsed = 0;
        if (!parse_size_t_arg(token, parsed)) return false;
        if (parsed > (size_t)std::numeric_limits<int>::max()) return false;
        if (seen.insert((int)parsed).second) devices.push_back((int)parsed);
        pos = end + 1;
    }
    return !devices.empty();
}

int select_cuda_devices(
    const int device_count,
    const std::vector<int>& requested_devices,
    const size_t requested_gpu_count,
    std::vector<int>& active_devices
) {
    active_devices.clear();
    if (device_count <= 0) {
        active_devices.push_back(0);
        return RETURN_SUCCESS;
    }

    if (requested_devices.empty()) {
        active_devices.reserve((size_t)device_count);
        for (int device = 0; device < device_count; device++) active_devices.push_back(device);
    } else {
        for (const int device : requested_devices) {
            if (device < 0 || device >= device_count) {
                std::cerr << "Requested CUDA device " << device
                          << " is outside available range [0, "
                          << (device_count - 1) << "]." << std::endl;
                return RETURN_ERROR;
            }
            active_devices.push_back(device);
        }
    }

    if (requested_gpu_count > 0 && requested_gpu_count < active_devices.size()) {
        active_devices.resize(requested_gpu_count);
    } else if (requested_gpu_count > active_devices.size()) {
        std::cerr << "Warning: requested " << requested_gpu_count
                  << " GPU worker(s), but only " << active_devices.size()
                  << " selected CUDA device(s) are available; using "
                  << active_devices.size() << "." << std::endl;
    }

    if (active_devices.empty()) {
        std::cerr << "No CUDA devices selected." << std::endl;
        return RETURN_ERROR;
    }
    return RETURN_SUCCESS;
}

void reset_cuda_after_failed_algorithm(const std::string& algorithm) {
    cudaError_t pending = cudaGetLastError();
    if (pending != cudaSuccess) {
        std::cerr << "Clearing CUDA error after failed algorithm " << algorithm
                  << ": " << cudaGetErrorString(pending)
                  << " (" << pending << ")" << std::endl;
    }

    cudaError_t status = cudaDeviceReset();
    if (status != cudaSuccess) {
        std::cerr << "Warning: cudaDeviceReset failed after algorithm " << algorithm
                  << ": " << cudaGetErrorString(status)
                  << " (" << status << ")" << std::endl;
        cudaGetLastError();
    }
}

bool env_flag_enabled(const char* const env_name);
void set_benchmark_search_cutoffs(
    bool outer_enabled,
    double outer_seconds,
    bool local_enabled,
    double local_seconds,
    size_t runs
);
void restore_benchmark_outer_cutoff(bool outer_enabled, double outer_seconds);

struct benchmark_summary_t {
    std::string algorithm;
    std::string selected_config;
    bool success;
    double total_seconds;
    double cold_start_seconds;
    double compression_seconds;
    size_t size_bytes;
    size_t rank_escape_bytes;
    size_t rank_delta_escape_bytes;
    size_t rank_value_escape_bytes;
    size_t rank_base_128b_ops;
    size_t rank_escape_warp_ops;
    size_t rank_selection_score;
};

bool rank_pair_bits_is_supported(const word_t pair_bits) {
    return pair_bits == 0 || pair_bits == 1 || pair_bits == 2 || pair_bits == 4 || pair_bits == 8 || pair_bits == 16 || pair_bits == 32;
}

bool rank_packed_pair_bits_is_supported(const word_t pair_bits) {
    return pair_bits == 1 || pair_bits == 2 || pair_bits == 4 || pair_bits == 8 || pair_bits == 16 || pair_bits == 32;
}

bool parse_unsigned_after_token(const std::string& name, size_t& pos, const char token, word_t& value);
bool parse_block_threads_suffix(const std::string& name, size_t& pos, word_t& block_threads) {
    if (name.compare(pos, 2, "_B") != 0) return false;
    pos += 2;
    if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
    word_t parsed_block_threads = 0;
    while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
        parsed_block_threads = parsed_block_threads * 10 + (name[pos] - '0');
        if (parsed_block_threads > BLOCK_SIZE_THREADS) return false;
        pos++;
    }
    if (!csr_dtans_block_threads_is_valid(parsed_block_threads) || parsed_block_threads == 0) return false;
    block_threads = parsed_block_threads;
    return true;
}

bool parse_rank_algorithm(
    const char* algorithm,
    word_t& pair_bits,
    word_t& delta_bits,
    word_t& value_bits,
    bool& permuted,
    word_t& block_threads
) {
    const std::string prefix = "CSR-dtANS_RANK";
    const std::string name = algorithm;
    if (!name.starts_with(prefix)) return false;

    size_t digit_start = prefix.size();
    if (digit_start < name.size() && name[digit_start] == '_') digit_start++;
    size_t digit_end = digit_start;
    word_t parsed_pair_bits = 0;
    while (digit_end < name.size() && name[digit_end] >= '0' && name[digit_end] <= '9') {
        parsed_pair_bits = parsed_pair_bits * 10 + (name[digit_end] - '0');
        if (parsed_pair_bits > 32) return false;
        digit_end++;
    }
    if (digit_end == digit_start || !rank_pair_bits_is_supported(parsed_pair_bits)) return false;

    pair_bits = parsed_pair_bits;
    delta_bits = RANK_AUTO_BITS;
    value_bits = RANK_AUTO_BITS;
    permuted = false;
    block_threads = 0;
    bool auto_tune = true;
    size_t pos = digit_end;

    while (pos < name.size()) {
        if (name.compare(pos, 5, "_AUTO") == 0) {
            pos += 5;
        } else if (name.compare(pos, 2, "_M") == 0) {
            auto_tune = false;
            pos += 2;
            if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
            word_t parsed_delta_bits = 0;
            while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                parsed_delta_bits = parsed_delta_bits * 10 + (name[pos] - '0');
                if (parsed_delta_bits > pair_bits) return false;
                pos++;
            }
            delta_bits = parsed_delta_bits;
            value_bits = pair_bits - delta_bits;
            if (pos < name.size() && name.compare(pos, 2, "_N") == 0) {
                pos += 2;
                if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
                word_t parsed_value_bits = 0;
                while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                    parsed_value_bits = parsed_value_bits * 10 + (name[pos] - '0');
                    if (parsed_value_bits > pair_bits) return false;
                    pos++;
                }
                value_bits = parsed_value_bits;
            }
        } else if (name.compare(pos, 9, "_PERMUTED") == 0) {
            permuted = true;
            pos += 9;
        } else if (parse_block_threads_suffix(name, pos, block_threads)) {
            // Parsed by helper.
        } else {
            return false;
        }
    }

    if (!auto_tune) {
        if (delta_bits > pair_bits || delta_bits + value_bits != pair_bits) return false;
    }
    return true;
}

bool parse_rank_algorithm(const char* algorithm, word_t& pair_bits, word_t& delta_bits, word_t& value_bits, bool& permuted) {
    word_t block_threads = 0;
    return parse_rank_algorithm(algorithm, pair_bits, delta_bits, value_bits, permuted, block_threads);
}

bool rank_reg_block_threads_is_valid(const word_t block_threads) {
    return block_threads == 0
        || (block_threads >= WARP_SIZE
            && block_threads <= BLOCK_SIZE_THREADS
            && block_threads % WARP_SIZE == 0
            && (block_threads & (block_threads - 1)) == 0);
}

word_t rank_reg_default_block_threads(const word_t requested_block_threads) {
    if (requested_block_threads != 0) return requested_block_threads;

    const char* const env_value = std::getenv("CSR_DTANS_RANK_REG_BLOCK_THREADS");
    if (!env_value || env_value[0] == '\0') return BLOCK_SIZE_THREADS;

    char* end = nullptr;
    const unsigned long parsed = std::strtoul(env_value, &end, 10);
    if (end == env_value) return BLOCK_SIZE_THREADS;
    const word_t parsed_threads = (word_t)parsed;
    return rank_reg_block_threads_is_valid(parsed_threads) && parsed_threads != 0
        ? parsed_threads
        : BLOCK_SIZE_THREADS;
}

std::vector<word_t> rank_reg_auto_block_thread_candidates(const word_t requested_block_threads) {
    if (requested_block_threads != 0) return {requested_block_threads};

    const char* const env_value = std::getenv("CSR_DTANS_RANK_REG_BLOCK_THREADS");
    if (env_value && env_value[0] != '\0') {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(env_value, &end, 10);
        if (end != env_value) {
            const word_t parsed_threads = (word_t)parsed;
            if (rank_reg_block_threads_is_valid(parsed_threads) && parsed_threads != 0) {
                return {parsed_threads};
            }
        }
    }

    return {BLOCK_SIZE_THREADS, 512, 256, 128};
}

bool parse_rank_reg_algorithm(const char* algorithm, word_t& pair_bits, word_t& delta_bits, word_t& value_bits, word_t& block_threads) {
    const std::string prefix = "CSR-dtANS_RANK_REG";
    const std::string name = algorithm;
    if (!name.starts_with(prefix)) return false;

    size_t pos = prefix.size();
    if (pos < name.size() && name[pos] == '_') pos++;
    if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;

    word_t parsed_pair_bits = 0;
    while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
        parsed_pair_bits = parsed_pair_bits * 10 + (name[pos] - '0');
        if (parsed_pair_bits > 32) return false;
        pos++;
    }
    if (!rank_pair_bits_is_supported(parsed_pair_bits)) return false;

    pair_bits = parsed_pair_bits;
    delta_bits = RANK_AUTO_BITS;
    value_bits = RANK_AUTO_BITS;
    block_threads = 0;
    bool auto_tune = true;

    while (pos < name.size()) {
        if (name.compare(pos, 5, "_AUTO") == 0) {
            pos += 5;
        } else if (name.compare(pos, 2, "_M") == 0) {
            auto_tune = false;
            pos += 2;
            if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
            word_t parsed_delta_bits = 0;
            while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                parsed_delta_bits = parsed_delta_bits * 10 + (name[pos] - '0');
                if (parsed_delta_bits > pair_bits) return false;
                pos++;
            }
            delta_bits = parsed_delta_bits;
            value_bits = pair_bits - delta_bits;
            if (pos < name.size() && name.compare(pos, 2, "_N") == 0) {
                pos += 2;
                if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
                word_t parsed_value_bits = 0;
                while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                    parsed_value_bits = parsed_value_bits * 10 + (name[pos] - '0');
                    if (parsed_value_bits > pair_bits) return false;
                    pos++;
                }
                value_bits = parsed_value_bits;
            }
        } else if (name.compare(pos, 2, "_B") == 0) {
            pos += 2;
            if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
            word_t parsed_block_threads = 0;
            while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                parsed_block_threads = parsed_block_threads * 10 + (name[pos] - '0');
                if (parsed_block_threads > BLOCK_SIZE_THREADS) return false;
                pos++;
            }
            if (!rank_reg_block_threads_is_valid(parsed_block_threads) || parsed_block_threads == 0) return false;
            block_threads = parsed_block_threads;
        } else {
            return false;
        }
    }

    if (pos != name.size()) return false;
    if (!auto_tune) {
        if (delta_bits > pair_bits || delta_bits + value_bits != pair_bits) return false;
    }
    return true;
}

bool parse_rank_reg_algorithm(const char* algorithm, word_t& pair_bits, word_t& delta_bits, word_t& value_bits) {
    word_t block_threads = 0;
    return parse_rank_reg_algorithm(algorithm, pair_bits, delta_bits, value_bits, block_threads);
}

bool parse_rank_sell_algorithm(
    const char* algorithm,
    word_t& pair_bits,
    word_t& slice_size,
    word_t& delta_bits,
    word_t& value_bits,
    word_t& block_threads
) {
    const std::string name = algorithm;
    const std::array<std::string, 2> prefixes = {
        "CSR-dtANS_RANK_SELL",
        "CSR-dtANS_SELL_RANK"
    };

    size_t pos = std::string::npos;
    for (const std::string& prefix : prefixes) {
        if (name.starts_with(prefix)) {
            pos = prefix.size();
            break;
        }
    }
    if (pos == std::string::npos) return false;
    if (pos < name.size() && name[pos] == '_') pos++;
    if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;

    word_t parsed_pair_bits = 0;
    while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
        parsed_pair_bits = parsed_pair_bits * 10 + (name[pos] - '0');
        if (parsed_pair_bits > 32) return false;
        pos++;
    }
    if (!rank_pair_bits_is_supported(parsed_pair_bits)) return false;

    pair_bits = parsed_pair_bits;
    slice_size = 32;
    delta_bits = RANK_AUTO_BITS;
    value_bits = RANK_AUTO_BITS;
    block_threads = 0;
    bool auto_tune = true;

    while (pos < name.size()) {
        if (name.compare(pos, 2, "_S") == 0) {
            pos += 2;
            if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
            word_t parsed_slice_size = 0;
            while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                parsed_slice_size = parsed_slice_size * 10 + (name[pos] - '0');
                if (parsed_slice_size > 32) return false;
                pos++;
            }
            if (!rank_sell_slice_size_is_supported(parsed_slice_size)) return false;
            slice_size = parsed_slice_size;
        } else if (name.compare(pos, 5, "_AUTO") == 0) {
            pos += 5;
        } else if (name.compare(pos, 2, "_M") == 0) {
            auto_tune = false;
            pos += 2;
            if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
            word_t parsed_delta_bits = 0;
            while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                parsed_delta_bits = parsed_delta_bits * 10 + (name[pos] - '0');
                if (parsed_delta_bits > pair_bits) return false;
                pos++;
            }
            delta_bits = parsed_delta_bits;
            value_bits = pair_bits - delta_bits;
            if (pos < name.size() && name.compare(pos, 2, "_N") == 0) {
                pos += 2;
                if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
                word_t parsed_value_bits = 0;
                while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                    parsed_value_bits = parsed_value_bits * 10 + (name[pos] - '0');
                    if (parsed_value_bits > pair_bits) return false;
                    pos++;
                }
                value_bits = parsed_value_bits;
            }
        } else if (parse_block_threads_suffix(name, pos, block_threads)) {
            // Parsed by helper.
        } else {
            return false;
        }
    }

    if (!auto_tune) {
        if (delta_bits > pair_bits || delta_bits + value_bits != pair_bits) return false;
    }
    return true;
}

bool parse_rank_sell_algorithm(
    const char* algorithm,
    word_t& pair_bits,
    word_t& slice_size,
    word_t& delta_bits,
    word_t& value_bits
) {
    word_t block_threads = 0;
    return parse_rank_sell_algorithm(algorithm, pair_bits, slice_size, delta_bits, value_bits, block_threads);
}

bool parse_rank_sell_best_algorithm(const char* algorithm) {
    const std::string name = algorithm;
    return name == "CSR-dtANS_RANK_SELL_BEST"
        || name == "CSR-dtANS_RANK_SELL_AUTO"
        || name == "CSR-dtANS_SELL_RANK_BEST"
        || name == "CSR-dtANS_SELL_RANK_AUTO";
}

bool parse_rank_multirow_algorithm(
    const char* algorithm,
    word_t& pair_bits,
    word_t& rows_per_thread,
    word_t& delta_bits,
    word_t& value_bits,
    word_t& block_threads
) {
    const std::string prefix = "CSR-dtANS_RANK_MULTI";
    const std::string name = algorithm;
    if (!name.starts_with(prefix)) return false;

    size_t pos = prefix.size();
    if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
    pair_bits = 0;
    while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
        pair_bits = pair_bits * 10 + (name[pos] - '0');
        if (pair_bits > 32) return false;
        pos++;
    }
    if (!rank_pair_bits_is_supported(pair_bits)) return false;
    if (pos >= name.size() || name[pos] != '_') return false;
    pos++;
    if (!parse_unsigned_after_token(name, pos, 'R', rows_per_thread)) return false;
    if (rows_per_thread == 0 || rows_per_thread > 8) return false;

    delta_bits = RANK_AUTO_BITS;
    value_bits = RANK_AUTO_BITS;
    block_threads = 0;
    bool auto_tune = true;
    while (pos < name.size()) {
        if (name.compare(pos, 5, "_AUTO") == 0) {
            pos += 5;
        } else if (name.compare(pos, 2, "_M") == 0) {
            auto_tune = false;
            pos += 2;
            if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
            delta_bits = 0;
            while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                delta_bits = delta_bits * 10 + (name[pos] - '0');
                if (delta_bits > pair_bits) return false;
                pos++;
            }
            value_bits = pair_bits - delta_bits;
            if (pos < name.size() && name.compare(pos, 2, "_N") == 0) {
                pos += 2;
                if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
                value_bits = 0;
                while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                    value_bits = value_bits * 10 + (name[pos] - '0');
                    if (value_bits > pair_bits) return false;
                    pos++;
                }
            }
        } else if (parse_block_threads_suffix(name, pos, block_threads)) {
            // Parsed by helper.
        } else {
            return false;
        }
    }
    if (pos != name.size()) return false;
    if (!auto_tune) {
        if (delta_bits + value_bits != pair_bits) return false;
    }
    return true;
}

bool parse_rank_multirow_algorithm(const char* algorithm, word_t& pair_bits, word_t& rows_per_thread, word_t& delta_bits, word_t& value_bits) {
    word_t block_threads = 0;
    return parse_rank_multirow_algorithm(algorithm, pair_bits, rows_per_thread, delta_bits, value_bits, block_threads);
}

bool parse_rank_row_group_algorithm(
    const char* algorithm,
    const char* prefix,
    word_t& pair_bits,
    word_t& delta_bits,
    word_t& value_bits,
    word_t* const block_threads
) {
    const std::string name = algorithm;
    if (!name.starts_with(prefix)) return false;

    size_t pos = std::strlen(prefix);
    if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
    pair_bits = 0;
    while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
        pair_bits = pair_bits * 10 + (name[pos] - '0');
        if (pair_bits > 32) return false;
        pos++;
    }
    if (!rank_pair_bits_is_supported(pair_bits)) return false;

    delta_bits = RANK_AUTO_BITS;
    value_bits = RANK_AUTO_BITS;
    if (block_threads) *block_threads = 0;
    bool auto_tune = true;
    while (pos < name.size()) {
        if (name.compare(pos, 5, "_AUTO") == 0) {
            pos += 5;
        } else if (name.compare(pos, 2, "_M") == 0) {
            auto_tune = false;
            pos += 2;
            if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
            delta_bits = 0;
            while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                delta_bits = delta_bits * 10 + (name[pos] - '0');
                if (delta_bits > pair_bits) return false;
                pos++;
            }
            value_bits = pair_bits - delta_bits;
            if (pos < name.size() && name.compare(pos, 2, "_N") == 0) {
                pos += 2;
                if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
                value_bits = 0;
                while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                    value_bits = value_bits * 10 + (name[pos] - '0');
                    if (value_bits > pair_bits) return false;
                    pos++;
                }
            }
        } else if (block_threads && parse_block_threads_suffix(name, pos, *block_threads)) {
            // Parsed by helper.
        } else {
            return false;
        }
    }
    if (pos != name.size()) return false;
    if (!auto_tune && delta_bits + value_bits != pair_bits) return false;
    return true;
}

bool parse_rank_row_group_algorithm(const char* algorithm, const char* prefix, word_t& pair_bits, word_t& delta_bits, word_t& value_bits) {
    return parse_rank_row_group_algorithm(algorithm, prefix, pair_bits, delta_bits, value_bits, nullptr);
}

bool parse_rank_warp_row_algorithm(const char* algorithm, word_t& pair_bits, word_t& delta_bits, word_t& value_bits, word_t& block_threads) {
    return parse_rank_row_group_algorithm(algorithm, "CSR-dtANS_RANK_WARP", pair_bits, delta_bits, value_bits, &block_threads);
}

bool parse_rank_warp_row_algorithm(const char* algorithm, word_t& pair_bits, word_t& delta_bits, word_t& value_bits) {
    word_t block_threads = 0;
    return parse_rank_warp_row_algorithm(algorithm, pair_bits, delta_bits, value_bits, block_threads);
}

bool parse_rank_block_row_algorithm(const char* algorithm, word_t& pair_bits, word_t& delta_bits, word_t& value_bits) {
    return parse_rank_row_group_algorithm(algorithm, "CSR-dtANS_RANK_BLOCK", pair_bits, delta_bits, value_bits);
}

bool parse_unsigned_after_token(const std::string& name, size_t& pos, const char token, word_t& value) {
    if (pos >= name.size() || name[pos] != token) return false;
    pos++;
    if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
    value = 0;
    while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
        value = value * 10 + (name[pos] - '0');
        pos++;
    }
    return true;
}

bool parse_rank_row_delta_algorithm(
    const char* algorithm,
    word_t& pair_bits,
    word_t& rows_per_warp,
    word_t& delta_bits,
    word_t& value_bits,
    word_t& block_threads
) {
    const std::string prefix = "CSR-dtANS_RANK_ROWDELTA";
    const std::string name = algorithm;
    if (!name.starts_with(prefix)) return false;

    size_t pos = prefix.size();
    if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
    pair_bits = 0;
    while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
        pair_bits = pair_bits * 10 + (name[pos] - '0');
        pos++;
    }
    if (!rank_pair_bits_is_supported(pair_bits)) return false;
    if (pos >= name.size() || name[pos] != '_') return false;
    pos++;
    if (!parse_unsigned_after_token(name, pos, 'C', rows_per_warp)) return false;

    delta_bits = RANK_AUTO_BITS;
    value_bits = RANK_AUTO_BITS;
    block_threads = 0;
    while (pos < name.size()) {
        if (name.compare(pos, 2, "_M") == 0) {
            pos += 2;
            if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
            delta_bits = 0;
            while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                delta_bits = delta_bits * 10 + (name[pos] - '0');
                pos++;
            }
            word_t row_bits = 0;
            word_t tmp = rows_per_warp;
            if (tmp == 0 || (tmp & (tmp - 1)) != 0) return false;
            while (tmp > 1) {
                tmp >>= 1;
                row_bits++;
            }
            if (row_bits > pair_bits || delta_bits > pair_bits - row_bits) return false;
            value_bits = pair_bits - row_bits - delta_bits;
        } else if (parse_block_threads_suffix(name, pos, block_threads)) {
            // Parsed by helper.
        } else {
            return false;
        }
    }
    return pos == name.size();
}

bool parse_rank_row_delta_algorithm(const char* algorithm, word_t& pair_bits, word_t& rows_per_warp, word_t& delta_bits, word_t& value_bits) {
    word_t block_threads = 0;
    return parse_rank_row_delta_algorithm(algorithm, pair_bits, rows_per_warp, delta_bits, value_bits, block_threads);
}

bool parse_simple_csr_algorithm(
    const char* algorithm,
    bool& fixed_nnz,
    index_t& elements_per_thread,
    word_t& block_threads
) {
    const std::string name = algorithm;
    fixed_nnz = false;
    elements_per_thread = 0;
    block_threads = 0;

    const std::string row_prefixes[] = {
        "CSR_SIMPLE_ROW",
        "CSR_THREAD_ROW",
        "CSR_ROW_THREAD"
    };
    for (const std::string& prefix : row_prefixes) {
        if (!name.starts_with(prefix)) continue;
        size_t pos = prefix.size();
        if (pos == name.size()) return true;
        if (parse_block_threads_suffix(name, pos, block_threads) && pos == name.size()) return true;
        return false;
    }

    const std::string prefixes[] = {
        "CSR_SIMPLE_FIXED",
        "CSR_FIXED",
        "CSR_NNZ_FIXED"
    };

    for (const std::string& prefix : prefixes) {
        if (!name.starts_with(prefix)) continue;
        size_t pos = prefix.size();
        if (pos < name.size() && name[pos] == '_') pos++;
        if (pos < name.size() && name[pos] == 'K') pos++;
        if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;

        index_t parsed_elements = 0;
        while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
            parsed_elements = parsed_elements * 10 + (name[pos] - '0');
            if (parsed_elements > 4096) return false;
            pos++;
        }
        if (parsed_elements == 0) return false;
        if (pos < name.size()) {
            if (!parse_block_threads_suffix(name, pos, block_threads)) return false;
        }
        if (pos != name.size()) return false;

        fixed_nnz = true;
        elements_per_thread = parsed_elements;
        return true;
    }

    return false;
}

bool parse_simple_csr_algorithm(const char* algorithm, bool& fixed_nnz, index_t& elements_per_thread) {
    word_t block_threads = 0;
    return parse_simple_csr_algorithm(algorithm, fixed_nnz, elements_per_thread, block_threads);
}

bool parse_dtans_algorithm(const char* algorithm, bool& permuted, word_t& block_threads) {
    const std::string name = algorithm;
    permuted = false;
    block_threads = 0;

    size_t pos = std::string("CSR-dtANS").size();
    if (!name.starts_with("CSR-dtANS")) return false;
    if (name.compare(pos, 9, "_PERMUTED") == 0) {
        permuted = true;
        pos += 9;
    }

    if (pos == name.size()) return true;
    if (parse_block_threads_suffix(name, pos, block_threads) && pos == name.size()) return true;
    return false;
}

bool parse_rank_best_algorithm(const char* algorithm, bool& permuted) {
    const std::string name = algorithm;
    permuted = false;
    if (name == "CSR-dtANS_RANK_AUTO" || name == "CSR-dtANS_RANK_BEST") return true;
    if (name == "CSR-dtANS_RANK_AUTO_PERMUTED" || name == "CSR-dtANS_RANK_BEST_PERMUTED") {
        permuted = true;
        return true;
    }
    return false;
}

bool parse_rank_parallel_adaptive_algorithm(const char* algorithm) {
    const std::string name = algorithm;
    return name == "CSR-dtANS_RANK_ADAPTIVE"
        || name == "CSR-dtANS_RANK_AUTO_PARALLEL"
        || name == "CSR-dtANS_RANK_BEST_PARALLEL"
        || name == "CSR-dtANS_RANK_BEST_FIXED";
}

bool parse_rank_best_all_algorithm(const char* algorithm, bool& exhaustive) {
    const std::string name = algorithm;
    exhaustive = false;
    if (name == "CSR-dtANS_RANK_BEST_ALL" || name == "CSR-dtANS_RANK_AUTO_ALL") return true;
    if (name == "CSR-dtANS_RANK_BEST_ALL_EXHAUSTIVE" || name == "CSR-dtANS_RANK_AUTO_ALL_EXHAUSTIVE") {
        exhaustive = true;
        return true;
    }
    return false;
}

bool parse_rank_nn_best_algorithm(const char* algorithm, bool& exhaustive) {
    const std::string name = algorithm;
    exhaustive = false;
    if (name == "CSR-dtANS_RANK_NN_BEST"
        || name == "CSR-dtANS_RANK_NN_AUTO"
        || name == "CSR-dtANS_RANK_BEST_NN"
        || name == "CSR-dtANS_RANK_AUTO_NN") {
        return true;
    }
    if (name == "CSR-dtANS_RANK_NN_BEST_EXHAUSTIVE"
        || name == "CSR-dtANS_RANK_NN_AUTO_EXHAUSTIVE"
        || name == "CSR-dtANS_RANK_BEST_NN_EXHAUSTIVE"
        || name == "CSR-dtANS_RANK_AUTO_NN_EXHAUSTIVE") {
        exhaustive = true;
        return true;
    }
    return false;
}

enum class rank_best_search_family_t {
    simple_row,
    simple,
    simple_fixed,
    rank,
    reg,
    fixed,
    multi,
    row_delta
};

bool parse_rank_family_best_algorithm(const char* algorithm, rank_best_search_family_t& family, bool& exhaustive) {
    std::string name = algorithm;
    exhaustive = false;
    if (name.ends_with("_EXHAUSTIVE")) {
        exhaustive = true;
        name.resize(name.size() - std::string("_EXHAUSTIVE").size());
    }

    if (name == "CSR_SIMPLE_ROW_BEST" || name == "CSR_SIMPLE_ROW_AUTO") {
        family = rank_best_search_family_t::simple_row;
        return true;
    }
    if (name == "CSR_SIMPLE_BEST" || name == "CSR_SIMPLE_AUTO") {
        family = rank_best_search_family_t::simple;
        return true;
    }
    if (name == "CSR_SIMPLE_FIXED_BEST" || name == "CSR_SIMPLE_FIXED_AUTO") {
        family = rank_best_search_family_t::simple_fixed;
        return true;
    }
    if (name == "CSR-dtANS_RANK_ONLY_BEST" || name == "CSR-dtANS_RANK_ONLY_AUTO") {
        family = rank_best_search_family_t::rank;
        return true;
    }
    if (name == "CSR-dtANS_RANK_REG_BEST" || name == "CSR-dtANS_RANK_REG_AUTO") {
        family = rank_best_search_family_t::reg;
        return true;
    }
    if (name == "CSR-dtANS_RANK_FIXED_BEST" || name == "CSR-dtANS_RANK_FIXED_AUTO") {
        family = rank_best_search_family_t::fixed;
        return true;
    }
    if (name == "CSR-dtANS_RANK_MULTI_BEST" || name == "CSR-dtANS_RANK_MULTI_AUTO") {
        family = rank_best_search_family_t::multi;
        return true;
    }
    if (name == "CSR-dtANS_RANK_ROWDELTA_BEST" || name == "CSR-dtANS_RANK_ROWDELTA_AUTO") {
        family = rank_best_search_family_t::row_delta;
        return true;
    }
    return false;
}

std::string selected_rank_best_config_name(
    const std::string& algorithm,
    const rank8_compression_stats_t& rank_stats
) {
    if (!rank_stats.selected_config.empty()) {
        std::string selected = rank_stats.selected_config;
        if (selected != "CSR_SIMPLE_ROW") {
            if (algorithm.find("PERMUTED") != std::string::npos && selected.find("PERMUTED") == std::string::npos) {
                selected += "_PERMUTED";
            }
        }
        return selected;
    }

    bool rank_best_permuted = false;
    if (!parse_rank_best_algorithm(algorithm.c_str(), rank_best_permuted)) return "";

    if (rank_stats.pair_bits == 0) {
        if (rank_stats.escape_bytes != 0 && rank_stats.escape_bytes != (size_t)-1) {
            return "CSR-dtANS_RANK0_M0_N0";
        }
        return "CSR_SIMPLE_ROW";
    }

    std::string selected = "CSR-dtANS_RANK" + std::to_string(rank_stats.pair_bits)
        + "_M" + std::to_string(rank_stats.delta_bits)
        + "_N" + std::to_string(rank_stats.value_bits);
    if (algorithm.find("PERMUTED") != std::string::npos) {
        selected += "_PERMUTED";
    }
    return selected;
}

bool parse_rank_fixed_algorithm(
    const char* algorithm,
    word_t& pair_bits,
    word_t& chunk_words,
    word_t& delta_bits,
    word_t& value_bits,
    word_t& block_threads
) {
    const std::string prefix = "CSR-dtANS_RANK_FIXED";
    const std::string name = algorithm;
    if (!name.starts_with(prefix)) return false;

    size_t pos = prefix.size();
    if (pos < name.size() && name[pos] == '_') pos++;
    if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;

    word_t parsed_pair_bits = 0;
    while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
        parsed_pair_bits = parsed_pair_bits * 10 + (name[pos] - '0');
        if (parsed_pair_bits > 32) return false;
        pos++;
    }
    if (!rank_pair_bits_is_supported(parsed_pair_bits)) return false;

    pair_bits = parsed_pair_bits;
    chunk_words = 1;
    delta_bits = RANK_AUTO_BITS;
    value_bits = RANK_AUTO_BITS;
    block_threads = 0;
    bool auto_tune = true;

    while (pos < name.size()) {
        if (name.compare(pos, 2, "_W") == 0) {
            pos += 2;
            if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
            word_t parsed_chunk_words = 0;
            while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                parsed_chunk_words = parsed_chunk_words * 10 + (name[pos] - '0');
                if (parsed_chunk_words > 1024) return false;
                pos++;
            }
            if (parsed_chunk_words == 0) return false;
            chunk_words = parsed_chunk_words;
        } else if (name.compare(pos, 2, "_M") == 0) {
            auto_tune = false;
            pos += 2;
            if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
            word_t parsed_delta_bits = 0;
            while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                parsed_delta_bits = parsed_delta_bits * 10 + (name[pos] - '0');
                if (parsed_delta_bits > pair_bits) return false;
                pos++;
            }
            delta_bits = parsed_delta_bits;
            value_bits = pair_bits - delta_bits;
            if (pos < name.size() && name.compare(pos, 2, "_N") == 0) {
                pos += 2;
                if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return false;
                word_t parsed_value_bits = 0;
                while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
                    parsed_value_bits = parsed_value_bits * 10 + (name[pos] - '0');
                    if (parsed_value_bits > pair_bits) return false;
                    pos++;
                }
                value_bits = parsed_value_bits;
            }
        } else if (name.compare(pos, 5, "_AUTO") == 0) {
            pos += 5;
        } else if (parse_block_threads_suffix(name, pos, block_threads)) {
            // Parsed by helper.
        } else {
            return false;
        }
    }

    if (!auto_tune) {
        if (delta_bits > pair_bits || delta_bits + value_bits != pair_bits) return false;
    }
    return true;
}

bool parse_rank_fixed_algorithm(const char* algorithm, word_t& pair_bits, word_t& chunk_words, word_t& delta_bits, word_t& value_bits) {
    word_t block_threads = 0;
    return parse_rank_fixed_algorithm(algorithm, pair_bits, chunk_words, delta_bits, value_bits, block_threads);
}

std::string csv_escape(const std::string& value) {
    if (value.find_first_of(",\"\n\r") == std::string::npos) return value;

    std::string escaped;
    escaped.reserve(value.size() + 2);
    escaped.push_back('"');
    for (const char c : value) {
        if (c == '"') escaped.push_back('"');
        escaped.push_back(c);
    }
    escaped.push_back('"');
    return escaped;
}

fs::path make_unique_csv_path(const fs::path& directory, const std::string& stem) {
    std::error_code error;
    fs::path candidate = directory / (stem + ".csv");
    if (!fs::exists(candidate, error)) return candidate;

    for (size_t suffix = 1;; suffix++) {
        error.clear();
        candidate = directory / (stem + "_" + std::to_string(suffix) + ".csv");
        if (!fs::exists(candidate, error)) return candidate;
    }
}

std::string lower_string(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return std::tolower(c);
    });
    return value;
}

bool input_directory(const std::string& input, fs::path& directory) {
    std::string path = input;
    const std::string matrix_market_prefix = "MM,";
    if (path.starts_with(matrix_market_prefix)) {
        path = path.substr(matrix_market_prefix.size());
    }

    std::error_code error;
    if (fs::is_directory(path, error)) {
        directory = fs::path(path);
        return true;
    }
    return false;
}

std::string matrix_descriptor_from_input(const std::string& input) {
    const std::string matrix_market_prefix = "MM,";
    if (input.starts_with(matrix_market_prefix)) return input;

    std::error_code error;
    const fs::path path(input);
    if (fs::is_regular_file(path, error) && lower_string(path.extension().string()) == ".mtx") {
        return matrix_market_prefix + path.string();
    }
    return input;
}

std::vector<fs::path> find_mtx_files(const fs::path& directory) {
    std::vector<fs::path> files;
    std::error_code error;
    for (fs::recursive_directory_iterator it(directory, error), end; it != end; it.increment(error)) {
        if (error) {
            std::cerr << "Warning: skipping path while scanning " << directory << ": " << error.message() << std::endl;
            error.clear();
            continue;
        }
        if (!it->is_regular_file(error)) continue;
        if (lower_string(it->path().extension().string()) == ".mtx") {
            files.push_back(it->path());
        }
    }

    std::sort(files.begin(), files.end());
    return files;
}

int benchmark_cusparse_coo(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& coo_row_ind, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, cusparseSpMVAlg_t alg = CUSPARSE_SPMV_ALG_DEFAULT, const char* alg_name = "DEFAULT", bool use_preprocess = false) {
    CudaContext context;
    compression_time_seconds = -1.0;

    CHECK_CALL(prepare_coo_matrix(header, coo_row_ind, coo_col_ind, coo_val, size));

    CHECK_CALL(check_free_memory(size));

    cusparseSpMatDescr_t coo_mat;
    CHECK_CALL(create_coo_matrix(coo_mat, header, coo_row_ind, coo_col_ind, coo_val));

    PREPARE_CUSPARSE
    CHECK_CALL(benchmark_cusparse(handle, alpha, beta, coo_mat, vec_desc, res_desc, scratch_res_desc, runs, kernel_time_seconds, alg, alg_name, use_preprocess));
    FINISH_CUSPARSE

    CHECK_CALL(destroy_coo_matrix(coo_mat));

    return 0;    
}

int benchmark_cusparse_csr(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, cusparseSpMVAlg_t alg = CUSPARSE_SPMV_ALG_DEFAULT, const char* alg_name = "DEFAULT", bool use_preprocess = false) {
    CudaContext context;
    compression_time_seconds = -1.0;

    std::vector<index_t> csr_row_ptr_trunc;
    CHECK_CALL(prepare_csr_matrix(header, csr_row_ptr, coo_col_ind, coo_val, csr_row_ptr_trunc, size));

    CHECK_CALL(check_free_memory(size));

    cusparseSpMatDescr_t csr_mat;
    CHECK_CALL(create_csr_matrix(csr_mat, header, csr_row_ptr_trunc, coo_col_ind, coo_val));

    PREPARE_CUSPARSE
    CHECK_CALL(benchmark_cusparse(handle, alpha, beta, csr_mat, vec_desc, res_desc, scratch_res_desc, runs, kernel_time_seconds, alg, alg_name, use_preprocess));
    FINISH_CUSPARSE

    CHECK_CALL(destroy_csr_matrix(csr_mat));

    return 0;
}

int benchmark_cusparse_csc(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, cusparseSpMVAlg_t alg = CUSPARSE_SPMV_ALG_DEFAULT, const char* alg_name = "DEFAULT", bool use_preprocess = false) {
    CudaContext context;
    compression_time_seconds = -1.0;

    std::vector<index_t> csc_col_offsets;
    std::vector<index_t> csc_row_ind;
    std::vector<value_t> csc_val;
    CHECK_CALL(prepare_csc_matrix(header, csr_row_ptr, coo_col_ind, coo_val, size, csc_col_offsets, csc_row_ind, csc_val));

    CHECK_CALL(check_free_memory(size));

    cusparseSpMatDescr_t csc_mat;
    CHECK_CALL(create_csc_matrix(csc_mat, header, csc_col_offsets, csc_row_ind, csc_val));

    PREPARE_CUSPARSE
    CHECK_CALL(benchmark_cusparse(handle, alpha, beta, csc_mat, vec_desc, res_desc, scratch_res_desc, runs, kernel_time_seconds, alg, alg_name, use_preprocess));
    FINISH_CUSPARSE

    CHECK_CALL(destroy_csc_matrix(csc_mat));

    return RETURN_SUCCESS;
}

int benchmark_simple_csr(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, const bool fixed_nnz, const index_t elements_per_thread, const word_t block_threads = 0) {
    (void)alpha;
    (void)beta;
    CudaContext context;

    std::vector<index_t> csr_row_ptr_trunc;
    const auto compression_start = steady_clock_t::now();
    CHECK_CALL(prepare_simple_csr_matrix(
        header,
        csr_row_ptr,
        coo_col_ind,
        coo_val,
        size,
        csr_row_ptr_trunc
    ));
    compression_time_seconds = elapsed_seconds(compression_start);

    CHECK_CALL(check_free_memory(size));

    simple_csr_spmat_t simple_csr_mat;
    CHECK_CALL(create_simple_csr_matrix(
        simple_csr_mat,
        csr_row_ptr_trunc,
        coo_col_ind,
        coo_val
    ));

    value_t *d_vec, *d_res, *d_scratch_res;
    CHECK_CALL(copy_vector_to_device(d_vec, vec));
    CHECK_CALL(copy_vector_to_device(d_res, res));
    CHECK_CALL(copy_vector_to_device(d_scratch_res, res));

    CHECK_CUDA(cudaDeviceSynchronize());
    if (fixed_nnz) {
        CHECK_CALL(simple_csr_fixed_spmat_vec_mul_kernel_benchmark(
            simple_csr_mat,
            d_vec,
            d_res,
            d_scratch_res,
            runs,
            kernel_time_seconds,
            elements_per_thread,
            block_threads
        ));
    } else {
        CHECK_CALL(simple_csr_row_spmat_vec_mul_kernel_benchmark(
            simple_csr_mat,
            d_vec,
            d_res,
            d_scratch_res,
            runs,
            kernel_time_seconds,
            block_threads
        ));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CALL(destroy_simple_csr_matrix(simple_csr_mat));
    CHECK_CUDA(cudaFree(d_vec));
    CHECK_CUDA(cudaFree(d_res));
    CHECK_CUDA(cudaFree(d_scratch_res));

    return RETURN_SUCCESS;
}

int benchmark_cusparse_sell(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, index_t slice_size = 32, cusparseSpMVAlg_t alg = CUSPARSE_SPMV_ALG_DEFAULT, const char* alg_name = "DEFAULT", bool use_preprocess = false) {  
    CudaContext context;
    compression_time_seconds = -1.0;

    std::vector<index_t> sell_slice_offsets;
    std::vector<index_t> sell_col_ind;
    std::vector<value_t> sell_val;
    CHECK_CALL(prepare_sell_matrix(header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, size, slice_size, sell_slice_offsets, sell_col_ind, sell_val));

    CHECK_CALL(check_free_memory(size));

    cusparseSpMatDescr_t sell_mat;
    CHECK_CALL(create_sell_matrix(sell_mat, header, coo_val, sell_slice_offsets, sell_col_ind, sell_val, slice_size));

    PREPARE_CUSPARSE
    CHECK_CALL(benchmark_cusparse(handle, alpha, beta, sell_mat, vec_desc, res_desc, scratch_res_desc, runs, kernel_time_seconds, alg, alg_name, use_preprocess));
    FINISH_CUSPARSE

    CHECK_CUSPARSE(cusparseDestroySpMat(sell_mat));

    return 0;
}

int benchmark_cusparse_ell(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, cusparseSpMVAlg_t alg = CUSPARSE_SPMV_ALG_DEFAULT, const char* alg_name = "DEFAULT") {
    if (header.nrows <= 0 || header.nrows > std::numeric_limits<index_t>::max()) {
        std::cerr << "Skipping ELL: invalid row count for cuSPARSE SlicedEll slice size." << std::endl;
        return RETURN_ERROR;
    }
    return benchmark_cusparse_sell(
        alpha,
        beta,
        header,
        row_lengths,
        csr_row_ptr,
        coo_col_ind,
        coo_val,
        vec,
        res,
        size,
        runs,
        kernel_time_seconds,
        compression_time_seconds,
        (index_t)header.nrows,
        alg,
        alg_name,
        false
    );
}

int benchmark_cusparse_bsr(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, index_t row_block_size, index_t col_block_size, cusparseOrder_t order, cusparseSpMVAlg_t alg = CUSPARSE_SPMV_ALG_DEFAULT, const char* alg_name = "DEFAULT", bool use_preprocess = false) {
    CudaContext context;
    compression_time_seconds = -1.0;

    std::vector<index_t> bsr_row_offsets;
    std::vector<index_t> bsr_col_ind;
    std::vector<value_t> bsr_val;
    CHECK_CALL(prepare_bsr_matrix(header, csr_row_ptr, coo_col_ind, coo_val, size, row_block_size, col_block_size, order, bsr_row_offsets, bsr_col_ind, bsr_val));

    cusparseSpMatDescr_t bsr_mat;
    CHECK_CALL(create_bsr_matrix(bsr_mat, header, bsr_row_offsets, bsr_col_ind, bsr_val, row_block_size, col_block_size, order));

    PREPARE_CUSPARSE
    CHECK_CALL(benchmark_cusparse(handle, alpha, beta, bsr_mat, vec_desc, res_desc, scratch_res_desc, runs, kernel_time_seconds, alg, alg_name, use_preprocess));
    FINISH_CUSPARSE

    CHECK_CALL(destroy_bsr_matrix(bsr_mat));

    return RETURN_SUCCESS;
}

int benchmark_cusparse_best(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& coo_row_ind, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds) {
    struct candidate_t {
        const char* name;
        size_t size;
        double kernel_time_seconds;
        int status;
    };

    compression_time_seconds = -1.0;
    candidate_t best { .name = nullptr, .size = (size_t)-1, .kernel_time_seconds = -1.0, .status = RETURN_ERROR };

    const auto consider_candidate = [&](const candidate_t& candidate) {
        if (candidate.status != RETURN_SUCCESS || candidate.kernel_time_seconds <= 0 || candidate.size == (size_t)-1) {
            std::cerr << "cuSPARSE best candidate " << candidate.name << " failed or produced invalid timing." << std::endl;
            return;
        }
        std::cerr << "cuSPARSE best candidate " << candidate.name
                  << " kernel_s=" << candidate.kernel_time_seconds
                  << " size_bytes=" << candidate.size
                  << std::endl;
        if (best.name == nullptr || candidate.kernel_time_seconds < best.kernel_time_seconds) {
            best = candidate;
        }
    };

    {
        candidate_t candidate { .name = "COO", .size = (size_t)-1, .kernel_time_seconds = -1.0, .status = RETURN_ERROR };
        double candidate_compression_seconds = -1.0;
        candidate.status = benchmark_cusparse_coo(alpha, beta, header, coo_row_ind, coo_col_ind, coo_val, vec, res, candidate.size, runs, candidate.kernel_time_seconds, candidate_compression_seconds);
        consider_candidate(candidate);
    }

    {
        candidate_t candidate { .name = "CSR", .size = (size_t)-1, .kernel_time_seconds = -1.0, .status = RETURN_ERROR };
        double candidate_compression_seconds = -1.0;
        candidate.status = benchmark_cusparse_csr(alpha, beta, header, csr_row_ptr, coo_col_ind, coo_val, vec, res, candidate.size, runs, candidate.kernel_time_seconds, candidate_compression_seconds);
        consider_candidate(candidate);
    }

    {
        candidate_t candidate { .name = "SELL", .size = (size_t)-1, .kernel_time_seconds = -1.0, .status = RETURN_ERROR };
        double candidate_compression_seconds = -1.0;
        candidate.status = benchmark_cusparse_sell(alpha, beta, header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, vec, res, candidate.size, runs, candidate.kernel_time_seconds, candidate_compression_seconds);
        consider_candidate(candidate);
    }

    if (best.name == nullptr) {
        std::cerr << "cuSPARSE best failed: no cuSPARSE format completed successfully." << std::endl;
        return RETURN_ERROR;
    }

    size = best.size;
    kernel_time_seconds = best.kernel_time_seconds;
    std::cerr << "cuSPARSE best selected " << best.name
              << " kernel_s=" << kernel_time_seconds
              << " size_bytes=" << size
              << std::endl;
    return RETURN_SUCCESS;
}

int benchmark_cusparse_best_measured(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& coo_row_ind, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, std::string& selected_config) {
    struct alg_spec_t {
        const char* name;
        cusparseSpMVAlg_t alg;
    };

    struct candidate_t {
        std::string name;
        size_t size = (size_t)-1;
        double kernel_time_seconds = -1.0;
        double cold_start_seconds = -1.0;
        bool success = false;
    };

    const alg_spec_t coo_algs[] = {
        {"DEFAULT", CUSPARSE_SPMV_ALG_DEFAULT},
        {"COO_ALG1", CUSPARSE_SPMV_COO_ALG1},
        {"COO_ALG2", CUSPARSE_SPMV_COO_ALG2},
    };
    const alg_spec_t csr_algs[] = {
        {"DEFAULT", CUSPARSE_SPMV_ALG_DEFAULT},
        {"CSR_ALG1", CUSPARSE_SPMV_CSR_ALG1},
        {"CSR_ALG2", CUSPARSE_SPMV_CSR_ALG2},
    };
    const alg_spec_t csc_algs[] = {
        {"DEFAULT", CUSPARSE_SPMV_ALG_DEFAULT},
        {"CSR_ALG1", CUSPARSE_SPMV_CSR_ALG1},
        {"CSR_ALG2", CUSPARSE_SPMV_CSR_ALG2},
    };
    const alg_spec_t sell_algs[] = {
        {"DEFAULT", CUSPARSE_SPMV_ALG_DEFAULT},
        {"SELL_ALG1", CUSPARSE_SPMV_SELL_ALG1},
    };
    const index_t sell_slice_sizes[] = {1, 2, 4, 8, 16, 32, 64, 128};

    bool has_best = false;
    candidate_t best;
    const auto tuning_start = steady_clock_t::now();

    const auto consider_candidate = [&](const candidate_t& candidate) {
        if (!candidate.success || candidate.kernel_time_seconds <= 0 || candidate.size == (size_t)-1) {
            std::cerr << "cuSPARSE best measured candidate " << candidate.name
                      << " failed or produced invalid timing." << std::endl;
            return;
        }

        std::cerr << "cuSPARSE best measured candidate " << candidate.name
                  << " kernel_s=" << candidate.kernel_time_seconds
                  << " size_bytes=" << candidate.size
                  << std::endl;

        if (!has_best
            || candidate.kernel_time_seconds < best.kernel_time_seconds
            || (candidate.kernel_time_seconds == best.kernel_time_seconds && candidate.size < best.size)) {
            has_best = true;
            best = candidate;
        }
    };

    const auto prepare_cutoff = [&]() {
        set_benchmark_search_cutoffs(false, 0.0, has_best, best.kernel_time_seconds, runs);
    };

    for (const alg_spec_t& alg : coo_algs) {
        candidate_t candidate;
        candidate.name = std::string("cuSPARSE_COO_") + alg.name;
        double candidate_compression_seconds = -1.0;
        prepare_cutoff();
        benchmark_runtime_clear_cold_start_seconds();
        candidate.success = benchmark_cusparse_coo(
            alpha,
            beta,
            header,
            coo_row_ind,
            coo_col_ind,
            coo_val,
            vec,
            res,
            candidate.size,
            runs,
            candidate.kernel_time_seconds,
            candidate_compression_seconds,
            alg.alg,
            candidate.name.c_str(),
            false
        ) == RETURN_SUCCESS;
        candidate.cold_start_seconds = benchmark_runtime_cold_start_seconds();
        restore_benchmark_outer_cutoff(false, 0.0);
        if (!candidate.success) reset_cuda_after_failed_algorithm(candidate.name);
        consider_candidate(candidate);
    }

    for (const alg_spec_t& alg : csr_algs) {
        candidate_t candidate;
        candidate.name = std::string("cuSPARSE_CSR_") + alg.name;
        double candidate_compression_seconds = -1.0;
        prepare_cutoff();
        benchmark_runtime_clear_cold_start_seconds();
        candidate.success = benchmark_cusparse_csr(
            alpha,
            beta,
            header,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            res,
            candidate.size,
            runs,
            candidate.kernel_time_seconds,
            candidate_compression_seconds,
            alg.alg,
            candidate.name.c_str(),
            false
        ) == RETURN_SUCCESS;
        candidate.cold_start_seconds = benchmark_runtime_cold_start_seconds();
        restore_benchmark_outer_cutoff(false, 0.0);
        if (!candidate.success) reset_cuda_after_failed_algorithm(candidate.name);
        consider_candidate(candidate);
    }

    for (const alg_spec_t& alg : csc_algs) {
        candidate_t candidate;
        candidate.name = std::string("cuSPARSE_CSC_") + alg.name;
        double candidate_compression_seconds = -1.0;
        prepare_cutoff();
        benchmark_runtime_clear_cold_start_seconds();
        candidate.success = benchmark_cusparse_csc(
            alpha,
            beta,
            header,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            res,
            candidate.size,
            runs,
            candidate.kernel_time_seconds,
            candidate_compression_seconds,
            alg.alg,
            candidate.name.c_str(),
            false
        ) == RETURN_SUCCESS;
        candidate.cold_start_seconds = benchmark_runtime_cold_start_seconds();
        restore_benchmark_outer_cutoff(false, 0.0);
        if (!candidate.success) reset_cuda_after_failed_algorithm(candidate.name);
        consider_candidate(candidate);
    }

    for (const index_t slice_size : sell_slice_sizes) {
        for (const alg_spec_t& alg : sell_algs) {
            candidate_t candidate;
            candidate.name = std::string("cuSPARSE_SELL_S") + std::to_string(slice_size)
                + "_" + alg.name;
            double candidate_compression_seconds = -1.0;
            prepare_cutoff();
            benchmark_runtime_clear_cold_start_seconds();
            candidate.success = benchmark_cusparse_sell(
                alpha,
                beta,
                header,
                row_lengths,
                csr_row_ptr,
                coo_col_ind,
                coo_val,
                vec,
                res,
                candidate.size,
                runs,
                candidate.kernel_time_seconds,
                candidate_compression_seconds,
                slice_size,
                alg.alg,
                candidate.name.c_str(),
                false
            ) == RETURN_SUCCESS;
            candidate.cold_start_seconds = benchmark_runtime_cold_start_seconds();
            restore_benchmark_outer_cutoff(false, 0.0);
            if (!candidate.success) reset_cuda_after_failed_algorithm(candidate.name);
            consider_candidate(candidate);
        }
    }

    for (const alg_spec_t& alg : sell_algs) {
        candidate_t candidate;
        candidate.name = std::string("cuSPARSE_ELL_") + alg.name;
        double candidate_compression_seconds = -1.0;
        prepare_cutoff();
        benchmark_runtime_clear_cold_start_seconds();
        candidate.success = benchmark_cusparse_ell(
            alpha,
            beta,
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            res,
            candidate.size,
            runs,
            candidate.kernel_time_seconds,
            candidate_compression_seconds,
            alg.alg,
            candidate.name.c_str()
        ) == RETURN_SUCCESS;
        candidate.cold_start_seconds = benchmark_runtime_cold_start_seconds();
        restore_benchmark_outer_cutoff(false, 0.0);
        if (!candidate.success) reset_cuda_after_failed_algorithm(candidate.name);
        consider_candidate(candidate);
    }

    if (!has_best) {
        std::cerr << "cuSPARSE best measured failed: no cuSPARSE candidate completed successfully." << std::endl;
        return RETURN_ERROR;
    }

    size = best.size;
    kernel_time_seconds = best.kernel_time_seconds;
    benchmark_runtime_set_cold_start_seconds(best.cold_start_seconds);
    compression_time_seconds = elapsed_seconds(tuning_start);
    selected_config = best.name;
    std::cerr << "cuSPARSE best measured selected " << selected_config
              << " kernel_s=" << kernel_time_seconds
              << " total_tune_s=" << compression_time_seconds
              << " size_bytes=" << size
              << std::endl;
    return RETURN_SUCCESS;
}

int benchmark_dtANS(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, std::vector<index_t> permutation = std::vector<index_t>(), const word_t block_threads = 0) {
    CudaContext context;
    
    std::vector<value_t> permuted_res;
    if (permutation.empty()) {
        permuted_res = std::move(res);
    } else {
        assert(permutation.size() == res.size());
        permuted_res.resize(res.size());
        for (size_t i = 0; i < res.size(); i++) {
            permuted_res[i] = res[permutation[i]];
        }
    }

    std::vector<word_t> stream;
    std::vector<size_t> offsets;
    decoding_table_t<decoding_table_digit_base_payload_entry_t> delta_digit_base_payload_table;
    decoding_table_t<decoding_table_digit_base_entry_t> value_digit_base_table;
    decoding_table_t<value_t> value_payload_table;
    word_t delta_escape;
    word_t value_escape;
    index_t blocks;
    const auto compression_start = steady_clock_t::now();
    CHECK_CALL(prepare_dtANS_matrix(header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, size, stream, offsets, delta_digit_base_payload_table, value_digit_base_table, value_payload_table, delta_escape, value_escape, blocks, permutation));
    compression_time_seconds = elapsed_seconds(compression_start);

    dtANS_spmat_t dtANS_mat;
    CHECK_CALL(create_dtANS_matrix(dtANS_mat, stream, offsets, delta_digit_base_payload_table, value_digit_base_table, value_payload_table, delta_escape, value_escape, blocks));

    value_t *d_vec, *d_permuted_res, *d_scratch_permuted_res;
    CHECK_CALL(copy_vector_to_device(d_vec, vec));
    CHECK_CALL(copy_vector_to_device(d_permuted_res, permuted_res));
    CHECK_CALL(copy_vector_to_device(d_scratch_permuted_res, permuted_res));

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CALL(dtANS_spmat_vec_mul_kernel_benchmark(dtANS_mat, d_vec, d_permuted_res, d_scratch_permuted_res, runs, kernel_time_seconds, block_threads));
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CALL(destroy_dtANS_matrix(dtANS_mat));
    CHECK_CUDA(cudaFree(d_vec));
    CHECK_CUDA(cudaFree(d_permuted_res));
    CHECK_CUDA(cudaFree(d_scratch_permuted_res));

    return 0;
}

int benchmark_rank8_fixed_config(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, rank8_compression_stats_t& rank_stats, word_t pair_bits, word_t delta_bits, word_t value_bits, std::vector<index_t> permutation = std::vector<index_t>(), word_t rows_per_thread = 1, const word_t block_threads = 0) {
    CudaContext context;
    if (delta_bits == RANK_AUTO_BITS || value_bits == RANK_AUTO_BITS || delta_bits + value_bits != pair_bits) {
        std::cerr << "Invalid fixed RANK config: pair_bits=" << pair_bits
                  << " m=" << delta_bits
                  << " n=" << value_bits
                  << std::endl;
        return RETURN_ERROR;
    }

    std::vector<value_t> permuted_res;
    if (permutation.empty()) {
        permuted_res = std::move(res);
    } else {
        assert(permutation.size() == res.size());
        permuted_res.resize(res.size());
        for (size_t i = 0; i < res.size(); i++) {
            permuted_res[i] = res[permutation[i]];
        }
    }

    std::vector<word_t> stream;
    std::vector<size_t> offsets;
    std::vector<index_t> delta_decode_table;
    std::vector<value_t> value_decode_table;
    index_t blocks;
    const auto compression_start = steady_clock_t::now();
    CHECK_CALL(prepare_rank8_matrix(header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, size, stream, offsets, delta_decode_table, value_decode_table, blocks, pair_bits, delta_bits, value_bits, permutation, &rank_stats.escape_bytes, &rank_stats.delta_escape_bytes, &rank_stats.value_escape_bytes, &rank_stats, rows_per_thread));
    compression_time_seconds = elapsed_seconds(compression_start);
    rank_stats.selected_config = rows_per_thread == 1
        ? "CSR-dtANS_RANK" + std::to_string(pair_bits)
            + "_M" + std::to_string(delta_bits)
            + "_N" + std::to_string(value_bits)
        : "CSR-dtANS_RANK_MULTI" + std::to_string(pair_bits)
            + "_R" + std::to_string(rows_per_thread)
            + "_M" + std::to_string(delta_bits)
            + "_N" + std::to_string(value_bits);
    if (block_threads != 0) rank_stats.selected_config += "_B" + std::to_string(block_threads);

    rank8_spmat_t rank8_mat;
    CHECK_CALL(create_rank8_matrix(rank8_mat, stream, offsets, delta_decode_table, value_decode_table, pair_bits, delta_bits, value_bits, blocks, header.nrows, rows_per_thread));

    value_t *d_vec, *d_permuted_res, *d_scratch_permuted_res;
    CHECK_CALL(copy_vector_to_device(d_vec, vec));
    CHECK_CALL(copy_vector_to_device(d_permuted_res, permuted_res));
    CHECK_CALL(copy_vector_to_device(d_scratch_permuted_res, permuted_res));

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CALL(rank8_spmat_vec_mul_kernel_benchmark(rank8_mat, d_vec, d_permuted_res, d_scratch_permuted_res, runs, kernel_time_seconds, block_threads));
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CALL(destroy_rank8_matrix(rank8_mat));
    CHECK_CUDA(cudaFree(d_vec));
    CHECK_CUDA(cudaFree(d_permuted_res));
    CHECK_CUDA(cudaFree(d_scratch_permuted_res));

    return 0;
}

int benchmark_rank_reg_fixed_config(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, rank8_compression_stats_t& rank_stats, word_t pair_bits, word_t delta_bits, word_t value_bits, word_t block_threads = 0, std::vector<index_t> permutation = std::vector<index_t>()) {
    (void)alpha;
    (void)beta;
    CudaContext context;
    if (delta_bits == RANK_AUTO_BITS || value_bits == RANK_AUTO_BITS || delta_bits + value_bits != pair_bits) {
        std::cerr << "Invalid fixed RANK_REG config: pair_bits=" << pair_bits
                  << " m=" << delta_bits
                  << " n=" << value_bits
                  << std::endl;
        return RETURN_ERROR;
    }
    block_threads = rank_reg_default_block_threads(block_threads);

    std::vector<value_t> permuted_res;
    if (permutation.empty()) {
        permuted_res = std::move(res);
    } else {
        assert(permutation.size() == res.size());
        permuted_res.resize(res.size());
        for (size_t i = 0; i < res.size(); i++) {
            permuted_res[i] = res[permutation[i]];
        }
    }

    std::vector<word_t> stream;
    std::vector<size_t> offsets;
    std::vector<index_t> delta_decode_table;
    std::vector<value_t> value_decode_table;
    index_t blocks;
    const auto compression_start = steady_clock_t::now();
    CHECK_CALL(prepare_rank8_matrix(header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, size, stream, offsets, delta_decode_table, value_decode_table, blocks, pair_bits, delta_bits, value_bits, permutation, &rank_stats.escape_bytes, &rank_stats.delta_escape_bytes, &rank_stats.value_escape_bytes, &rank_stats, 1));
    compression_time_seconds = elapsed_seconds(compression_start);
    rank_stats.selected_config = "CSR-dtANS_RANK_REG" + std::to_string(pair_bits)
        + "_M" + std::to_string(delta_bits)
        + "_N" + std::to_string(value_bits)
        + "_B" + std::to_string(block_threads);

    rank8_spmat_t rank8_mat;
    CHECK_CALL(create_rank8_matrix(rank8_mat, stream, offsets, delta_decode_table, value_decode_table, pair_bits, delta_bits, value_bits, blocks, header.nrows, 1));

    value_t *d_vec, *d_permuted_res, *d_scratch_permuted_res;
    CHECK_CALL(copy_vector_to_device(d_vec, vec));
    CHECK_CALL(copy_vector_to_device(d_permuted_res, permuted_res));
    CHECK_CALL(copy_vector_to_device(d_scratch_permuted_res, permuted_res));

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CALL(rank_reg_spmat_vec_mul_kernel_benchmark(rank8_mat, d_vec, d_permuted_res, d_scratch_permuted_res, runs, kernel_time_seconds, block_threads));
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CALL(destroy_rank8_matrix(rank8_mat));
    CHECK_CUDA(cudaFree(d_vec));
    CHECK_CUDA(cudaFree(d_permuted_res));
    CHECK_CUDA(cudaFree(d_scratch_permuted_res));

    return RETURN_SUCCESS;
}

int benchmark_rank_reg(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, rank8_compression_stats_t& rank_stats, word_t pair_bits, word_t delta_bits, word_t value_bits, word_t block_threads = 0, std::vector<index_t> permutation = std::vector<index_t>()) {
    if (delta_bits != RANK_AUTO_BITS || value_bits != RANK_AUTO_BITS) {
        return benchmark_rank_reg_fixed_config(
            alpha,
            beta,
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            res,
            size,
            runs,
            kernel_time_seconds,
            compression_time_seconds,
            rank_stats,
            pair_bits,
            delta_bits,
            value_bits,
            block_threads,
            permutation
        );
    }

    bool has_best = false;
    size_t best_size = (size_t)-1;
    double best_kernel_time_seconds = -1.0;
    double best_cold_start_seconds = -1.0;
    double best_single_compression_time_seconds = -1.0;
    rank8_compression_stats_t best_stats;
    const auto tuning_start = steady_clock_t::now();
    const bool outer_cutoff_enabled = benchmark_runtime_has_cutoff();
    const double outer_cutoff_seconds = benchmark_runtime_cutoff_seconds();

    const std::vector<word_t> block_thread_candidates = rank_reg_auto_block_thread_candidates(block_threads);
    for (word_t candidate_delta_bits = 0; candidate_delta_bits <= pair_bits; candidate_delta_bits++) {
        const word_t candidate_value_bits = pair_bits - candidate_delta_bits;
        for (const word_t candidate_block_threads : block_thread_candidates) {
        const std::string candidate_config = "CSR-dtANS_RANK_REG" + std::to_string(pair_bits)
            + "_M" + std::to_string(candidate_delta_bits)
            + "_N" + std::to_string(candidate_value_bits)
            + "_B" + std::to_string(candidate_block_threads);

        std::vector<value_t> candidate_res = res;
        size_t candidate_size = (size_t)-1;
        double candidate_kernel_time_seconds = -1.0;
        double candidate_compression_time_seconds = -1.0;
        rank8_compression_stats_t candidate_stats;

        set_benchmark_search_cutoffs(outer_cutoff_enabled, outer_cutoff_seconds, has_best, best_kernel_time_seconds, runs);
        benchmark_runtime_clear_cold_start_seconds();
        const int status = benchmark_rank_reg_fixed_config(
            alpha,
            beta,
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            candidate_res,
            candidate_size,
            runs,
            candidate_kernel_time_seconds,
            candidate_compression_time_seconds,
            candidate_stats,
            pair_bits,
            candidate_delta_bits,
            candidate_value_bits,
            candidate_block_threads,
            permutation
        );
        const double candidate_cold_start_seconds = benchmark_runtime_cold_start_seconds();
        restore_benchmark_outer_cutoff(outer_cutoff_enabled, outer_cutoff_seconds);

        if (status != RETURN_SUCCESS || candidate_kernel_time_seconds <= 0 || candidate_size == (size_t)-1) {
            std::cerr << "RANK_REG measured candidate " << candidate_config
                      << " failed or produced invalid timing." << std::endl;
            reset_cuda_after_failed_algorithm(candidate_config);
            continue;
        }

        std::cerr << "RANK_REG measured candidate " << candidate_config
                  << " kernel_s=" << candidate_kernel_time_seconds
                  << " compress_s=" << candidate_compression_time_seconds
                  << " size_bytes=" << candidate_size
                  << " base_128B_ops=" << candidate_stats.packed_warp_ops
                  << " escape_128B_ops=" << candidate_stats.escape_warp_ops
                  << " total_128B_est=" << candidate_stats.selection_score
                  << std::endl;

        const bool better = !has_best
            || candidate_kernel_time_seconds < best_kernel_time_seconds
            || (candidate_kernel_time_seconds == best_kernel_time_seconds && candidate_size < best_size);
        if (better) {
            has_best = true;
            best_size = candidate_size;
            best_kernel_time_seconds = candidate_kernel_time_seconds;
            best_cold_start_seconds = candidate_cold_start_seconds;
            best_single_compression_time_seconds = candidate_compression_time_seconds;
            best_stats = candidate_stats;
        }
        }
    }

    if (!has_best) {
        std::cerr << "RANK_REG" << pair_bits << " measured auto-tune failed: no m/n config completed successfully." << std::endl;
        return RETURN_ERROR;
    }

    size = best_size;
    kernel_time_seconds = best_kernel_time_seconds;
    benchmark_runtime_set_cold_start_seconds(best_cold_start_seconds);
    compression_time_seconds = elapsed_seconds(tuning_start);
    rank_stats = best_stats;
    std::cerr << "RANK_REG" << pair_bits
              << " measured auto selected "
              << rank_stats.selected_config
              << " kernel_s=" << kernel_time_seconds
              << " selected_compress_s=" << best_single_compression_time_seconds
              << " total_tune_s=" << compression_time_seconds
              << " size_bytes=" << size
              << std::endl;
    return RETURN_SUCCESS;
}

int benchmark_rank_sell_fixed_config(
    value_t alpha,
    value_t beta,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    const std::vector<value_t>& vec,
    std::vector<value_t>& res,
    size_t& size,
    const size_t runs,
    double& kernel_time_seconds,
    double& compression_time_seconds,
    rank8_compression_stats_t& rank_stats,
    word_t pair_bits,
    word_t slice_size,
    word_t delta_bits,
    word_t value_bits,
    const word_t block_threads = 0
) {
    (void)alpha;
    (void)beta;
    CudaContext context;
    if (delta_bits == RANK_AUTO_BITS || value_bits == RANK_AUTO_BITS || delta_bits + value_bits != pair_bits) {
        std::cerr << "Invalid fixed SELL-RANK config: pair_bits=" << pair_bits
                  << " slice=" << slice_size
                  << " m=" << delta_bits
                  << " n=" << value_bits
                  << std::endl;
        return RETURN_ERROR;
    }
    if (!rank_sell_slice_size_is_supported(slice_size)) {
        std::cerr << "Invalid SELL-RANK slice size: " << slice_size << std::endl;
        return RETURN_ERROR;
    }

    std::vector<word_t> packed_stream;
    std::vector<word_t> escape_stream;
    std::vector<size_t> packed_offsets;
    std::vector<size_t> escape_offsets;
    std::vector<index_t> slice_lengths;
    std::vector<index_t> delta_decode_table;
    std::vector<value_t> value_decode_table;

    const auto compression_start = steady_clock_t::now();
    CHECK_CALL(prepare_rank_sell_matrix(
        header,
        row_lengths,
        csr_row_ptr,
        coo_col_ind,
        coo_val,
        size,
        packed_stream,
        escape_stream,
        packed_offsets,
        escape_offsets,
        slice_lengths,
        delta_decode_table,
        value_decode_table,
        pair_bits,
        delta_bits,
        value_bits,
        slice_size,
        &rank_stats
    ));
    compression_time_seconds = elapsed_seconds(compression_start);
    rank_stats.selected_config = "CSR-dtANS_RANK_SELL" + std::to_string(pair_bits)
        + "_S" + std::to_string(slice_size)
        + "_M" + std::to_string(delta_bits)
        + "_N" + std::to_string(value_bits);
    if (block_threads != 0) rank_stats.selected_config += "_B" + std::to_string(block_threads);

    rank_sell_spmat_t rank_sell_mat;
    CHECK_CALL(create_rank_sell_matrix(
        rank_sell_mat,
        header,
        row_lengths,
        packed_stream,
        escape_stream,
        packed_offsets,
        escape_offsets,
        slice_lengths,
        delta_decode_table,
        value_decode_table,
        pair_bits,
        delta_bits,
        value_bits,
        slice_size
    ));

    value_t *d_vec = nullptr;
    value_t *d_res = nullptr;
    value_t *d_scratch_res = nullptr;
    CHECK_CALL(copy_vector_to_device(d_vec, vec));
    CHECK_CALL(copy_vector_to_device(d_res, res));
    CHECK_CALL(copy_vector_to_device(d_scratch_res, res));

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CALL(rank_sell_spmat_vec_mul_kernel_benchmark(
        rank_sell_mat,
        d_vec,
        d_res,
        d_scratch_res,
        runs,
        kernel_time_seconds,
        block_threads
    ));
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CALL(destroy_rank_sell_matrix(rank_sell_mat));
    CHECK_CUDA(cudaFree(d_vec));
    CHECK_CUDA(cudaFree(d_res));
    CHECK_CUDA(cudaFree(d_scratch_res));

    return RETURN_SUCCESS;
}

int benchmark_rank_sell(
    value_t alpha,
    value_t beta,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    const std::vector<value_t>& vec,
    std::vector<value_t>& res,
    size_t& size,
    const size_t runs,
    double& kernel_time_seconds,
    double& compression_time_seconds,
    rank8_compression_stats_t& rank_stats,
    word_t pair_bits,
    word_t slice_size,
    word_t delta_bits,
    word_t value_bits,
    const word_t block_threads = 0
) {
    if (delta_bits != RANK_AUTO_BITS || value_bits != RANK_AUTO_BITS) {
        return benchmark_rank_sell_fixed_config(
            alpha,
            beta,
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            res,
            size,
            runs,
            kernel_time_seconds,
            compression_time_seconds,
            rank_stats,
            pair_bits,
            slice_size,
            delta_bits,
            value_bits,
            block_threads
        );
    }

    bool has_best = false;
    size_t best_size = (size_t)-1;
    double best_kernel_time_seconds = -1.0;
    double best_cold_start_seconds = -1.0;
    double best_single_compression_time_seconds = -1.0;
    rank8_compression_stats_t best_stats;
    const auto tuning_start = steady_clock_t::now();
    const bool outer_cutoff_enabled = benchmark_runtime_has_cutoff();
    const double outer_cutoff_seconds = benchmark_runtime_cutoff_seconds();

    for (word_t candidate_delta_bits = 0; candidate_delta_bits <= pair_bits; candidate_delta_bits++) {
        const word_t candidate_value_bits = pair_bits - candidate_delta_bits;
        const std::string candidate_config = "CSR-dtANS_RANK_SELL" + std::to_string(pair_bits)
            + "_S" + std::to_string(slice_size)
            + "_M" + std::to_string(candidate_delta_bits)
            + "_N" + std::to_string(candidate_value_bits)
            + (block_threads != 0 ? "_B" + std::to_string(block_threads) : "");

        std::vector<value_t> candidate_res = res;
        size_t candidate_size = (size_t)-1;
        double candidate_kernel_time_seconds = -1.0;
        double candidate_compression_time_seconds = -1.0;
        rank8_compression_stats_t candidate_stats;

        set_benchmark_search_cutoffs(outer_cutoff_enabled, outer_cutoff_seconds, has_best, best_kernel_time_seconds, runs);
        benchmark_runtime_clear_cold_start_seconds();
        const int status = benchmark_rank_sell_fixed_config(
            alpha,
            beta,
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            candidate_res,
            candidate_size,
            runs,
            candidate_kernel_time_seconds,
            candidate_compression_time_seconds,
            candidate_stats,
            pair_bits,
            slice_size,
            candidate_delta_bits,
            candidate_value_bits,
            block_threads
        );
        const double candidate_cold_start_seconds = benchmark_runtime_cold_start_seconds();
        restore_benchmark_outer_cutoff(outer_cutoff_enabled, outer_cutoff_seconds);

        if (status != RETURN_SUCCESS || candidate_kernel_time_seconds <= 0 || candidate_size == (size_t)-1) {
            std::cerr << "SELL-RANK measured candidate " << candidate_config
                      << " failed or produced invalid timing." << std::endl;
            reset_cuda_after_failed_algorithm(candidate_config);
            continue;
        }

        std::cerr << "SELL-RANK measured candidate " << candidate_config
                  << " kernel_s=" << candidate_kernel_time_seconds
                  << " compress_s=" << candidate_compression_time_seconds
                  << " size_bytes=" << candidate_size
                  << " base_128B_ops=" << candidate_stats.packed_warp_ops
                  << " escape_128B_ops=" << candidate_stats.escape_warp_ops
                  << " total_128B_est=" << candidate_stats.selection_score
                  << std::endl;

        const bool better = !has_best
            || candidate_kernel_time_seconds < best_kernel_time_seconds
            || (candidate_kernel_time_seconds == best_kernel_time_seconds && candidate_size < best_size);
        if (better) {
            has_best = true;
            best_size = candidate_size;
            best_kernel_time_seconds = candidate_kernel_time_seconds;
            best_cold_start_seconds = candidate_cold_start_seconds;
            best_single_compression_time_seconds = candidate_compression_time_seconds;
            best_stats = candidate_stats;
        }
    }

    if (!has_best) {
        std::cerr << "SELL-RANK" << pair_bits << " S" << slice_size
                  << " measured auto-tune failed: no m/n config completed successfully." << std::endl;
        return RETURN_ERROR;
    }

    size = best_size;
    kernel_time_seconds = best_kernel_time_seconds;
    benchmark_runtime_set_cold_start_seconds(best_cold_start_seconds);
    compression_time_seconds = elapsed_seconds(tuning_start);
    rank_stats = best_stats;
    std::cerr << "SELL-RANK" << pair_bits << " S" << slice_size
              << " measured auto selected "
              << rank_stats.selected_config
              << " kernel_s=" << kernel_time_seconds
              << " selected_compress_s=" << best_single_compression_time_seconds
              << " total_tune_s=" << compression_time_seconds
              << " size_bytes=" << size
              << std::endl;
    return RETURN_SUCCESS;
}

int benchmark_rank_sell_best(
    value_t alpha,
    value_t beta,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    const std::vector<value_t>& vec,
    std::vector<value_t>& res,
    size_t& size,
    const size_t runs,
    double& kernel_time_seconds,
    double& compression_time_seconds,
    rank8_compression_stats_t& rank_stats
) {
    const std::vector<word_t> pair_bits_list = {8, 16, 4, 32, 2, 1, 0};
    const std::vector<word_t> slice_sizes = {32, 16, 8, 4, 2, 1};
    bool has_best = false;
    size_t best_size = (size_t)-1;
    double best_kernel_time_seconds = -1.0;
    double best_cold_start_seconds = -1.0;
    double best_candidate_compression_seconds = -1.0;
    rank8_compression_stats_t best_stats;
    const auto tuning_start = steady_clock_t::now();
    const bool outer_cutoff_enabled = benchmark_runtime_has_cutoff();
    const double outer_cutoff_seconds = benchmark_runtime_cutoff_seconds();

    for (const word_t pair_bits : pair_bits_list) {
        for (const word_t slice_size : slice_sizes) {
            std::vector<value_t> candidate_res = res;
            size_t candidate_size = (size_t)-1;
            double candidate_kernel_time_seconds = -1.0;
            double candidate_compression_time_seconds = -1.0;
            rank8_compression_stats_t candidate_stats;

            set_benchmark_search_cutoffs(outer_cutoff_enabled, outer_cutoff_seconds, has_best, best_kernel_time_seconds, runs);
            benchmark_runtime_clear_cold_start_seconds();
            const int status = benchmark_rank_sell(
                alpha,
                beta,
                header,
                row_lengths,
                csr_row_ptr,
                coo_col_ind,
                coo_val,
                vec,
                candidate_res,
                candidate_size,
                runs,
                candidate_kernel_time_seconds,
                candidate_compression_time_seconds,
                candidate_stats,
                pair_bits,
                slice_size,
                RANK_AUTO_BITS,
                RANK_AUTO_BITS
            );
            const double candidate_cold_start_seconds = benchmark_runtime_cold_start_seconds();
            restore_benchmark_outer_cutoff(outer_cutoff_enabled, outer_cutoff_seconds);

            const std::string candidate_name = "CSR-dtANS_RANK_SELL" + std::to_string(pair_bits)
                + "_S" + std::to_string(slice_size);
            if (status != RETURN_SUCCESS || candidate_kernel_time_seconds <= 0 || candidate_size == (size_t)-1) {
                std::cerr << "SELL-RANK best candidate " << candidate_name
                          << " failed or produced invalid timing." << std::endl;
                reset_cuda_after_failed_algorithm(candidate_name);
                continue;
            }

            std::cerr << "SELL-RANK best candidate " << candidate_name
                      << " selected_config=" << candidate_stats.selected_config
                      << " kernel_s=" << candidate_kernel_time_seconds
                      << " tune_s=" << candidate_compression_time_seconds
                      << " size_bytes=" << candidate_size
                      << std::endl;

            const bool better = !has_best
                || candidate_kernel_time_seconds < best_kernel_time_seconds
                || (candidate_kernel_time_seconds == best_kernel_time_seconds && candidate_size < best_size);
            if (better) {
                has_best = true;
                best_size = candidate_size;
                best_kernel_time_seconds = candidate_kernel_time_seconds;
                best_cold_start_seconds = candidate_cold_start_seconds;
                best_candidate_compression_seconds = candidate_compression_time_seconds;
                best_stats = candidate_stats;
            }
        }
    }

    if (!has_best) {
        std::cerr << "SELL-RANK best failed: no candidate completed successfully." << std::endl;
        return RETURN_ERROR;
    }

    size = best_size;
    kernel_time_seconds = best_kernel_time_seconds;
    benchmark_runtime_set_cold_start_seconds(best_cold_start_seconds);
    compression_time_seconds = elapsed_seconds(tuning_start);
    rank_stats = best_stats;
    std::cerr << "SELL-RANK best selected " << rank_stats.selected_config
              << " kernel_s=" << kernel_time_seconds
              << " selected_candidate_tune_s=" << best_candidate_compression_seconds
              << " total_tune_s=" << compression_time_seconds
              << " size_bytes=" << size
              << std::endl;
    return RETURN_SUCCESS;
}

int benchmark_rank8(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, rank8_compression_stats_t& rank_stats, word_t pair_bits, word_t delta_bits, word_t value_bits, std::vector<index_t> permutation = std::vector<index_t>(), word_t rows_per_thread = 1, const word_t block_threads = 0) {
    if (delta_bits != RANK_AUTO_BITS || value_bits != RANK_AUTO_BITS) {
        return benchmark_rank8_fixed_config(
            alpha,
            beta,
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            res,
            size,
            runs,
            kernel_time_seconds,
            compression_time_seconds,
            rank_stats,
            pair_bits,
            delta_bits,
            value_bits,
            permutation,
            rows_per_thread,
            block_threads
        );
    }

    bool has_best = false;
    size_t best_size = (size_t)-1;
    double best_kernel_time_seconds = -1.0;
    double best_cold_start_seconds = -1.0;
    double best_single_compression_time_seconds = -1.0;
    rank8_compression_stats_t best_stats;
    const auto tuning_start = steady_clock_t::now();
    const bool outer_cutoff_enabled = benchmark_runtime_has_cutoff();
    const double outer_cutoff_seconds = benchmark_runtime_cutoff_seconds();

    for (word_t candidate_delta_bits = 0; candidate_delta_bits <= pair_bits; candidate_delta_bits++) {
        const word_t candidate_value_bits = pair_bits - candidate_delta_bits;
        std::string candidate_config = rows_per_thread == 1
            ? "CSR-dtANS_RANK" + std::to_string(pair_bits)
                + "_M" + std::to_string(candidate_delta_bits)
                + "_N" + std::to_string(candidate_value_bits)
            : "CSR-dtANS_RANK_MULTI" + std::to_string(pair_bits)
                + "_R" + std::to_string(rows_per_thread)
                + "_M" + std::to_string(candidate_delta_bits)
                + "_N" + std::to_string(candidate_value_bits);
        if (block_threads != 0) candidate_config += "_B" + std::to_string(block_threads);

        std::vector<value_t> candidate_res = res;
        size_t candidate_size = (size_t)-1;
        double candidate_kernel_time_seconds = -1.0;
        double candidate_compression_time_seconds = -1.0;
        rank8_compression_stats_t candidate_stats;

        set_benchmark_search_cutoffs(outer_cutoff_enabled, outer_cutoff_seconds, has_best, best_kernel_time_seconds, runs);
        benchmark_runtime_clear_cold_start_seconds();
        const int status = benchmark_rank8_fixed_config(
            alpha,
            beta,
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            candidate_res,
            candidate_size,
            runs,
            candidate_kernel_time_seconds,
            candidate_compression_time_seconds,
            candidate_stats,
            pair_bits,
            candidate_delta_bits,
            candidate_value_bits,
            permutation,
            rows_per_thread,
            block_threads
        );
        const double candidate_cold_start_seconds = benchmark_runtime_cold_start_seconds();
        restore_benchmark_outer_cutoff(outer_cutoff_enabled, outer_cutoff_seconds);

        if (status != RETURN_SUCCESS || candidate_kernel_time_seconds <= 0 || candidate_size == (size_t)-1) {
            std::cerr << "RANK measured candidate " << candidate_config
                      << " failed or produced invalid timing." << std::endl;
            reset_cuda_after_failed_algorithm(candidate_config);
            continue;
        }

        std::cerr << "RANK measured candidate " << candidate_config
                  << " kernel_s=" << candidate_kernel_time_seconds
                  << " compress_s=" << candidate_compression_time_seconds
                  << " size_bytes=" << candidate_size
                  << " base_128B_ops=" << candidate_stats.packed_warp_ops
                  << " escape_128B_ops=" << candidate_stats.escape_warp_ops
                  << " total_128B_est=" << candidate_stats.selection_score
                  << std::endl;

        const bool better = !has_best
            || candidate_kernel_time_seconds < best_kernel_time_seconds
            || (candidate_kernel_time_seconds == best_kernel_time_seconds && candidate_size < best_size);
        if (better) {
            has_best = true;
            best_size = candidate_size;
            best_kernel_time_seconds = candidate_kernel_time_seconds;
            best_cold_start_seconds = candidate_cold_start_seconds;
            best_single_compression_time_seconds = candidate_compression_time_seconds;
            best_stats = candidate_stats;
        }
    }

    if (!has_best) {
        std::cerr << "RANK" << pair_bits << " measured auto-tune failed: no m/n config completed successfully." << std::endl;
        return RETURN_ERROR;
    }

    size = best_size;
    kernel_time_seconds = best_kernel_time_seconds;
    benchmark_runtime_set_cold_start_seconds(best_cold_start_seconds);
    compression_time_seconds = elapsed_seconds(tuning_start);
    rank_stats = best_stats;
    std::cerr << "RANK" << pair_bits;
    if (rows_per_thread != 1) std::cerr << " R" << rows_per_thread;
    std::cerr << " measured auto selected "
              << rank_stats.selected_config
              << " kernel_s=" << kernel_time_seconds
              << " selected_compress_s=" << best_single_compression_time_seconds
              << " total_tune_s=" << compression_time_seconds
              << " size_bytes=" << size
              << std::endl;
    return RETURN_SUCCESS;
}

int benchmark_rank_fixed_fixed_config(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, rank8_compression_stats_t& rank_stats, word_t pair_bits, word_t chunk_words, word_t delta_bits, word_t value_bits, const word_t block_threads = 0) {
    (void)alpha;
    (void)beta;
    CudaContext context;
    if (delta_bits == RANK_AUTO_BITS || value_bits == RANK_AUTO_BITS || delta_bits + value_bits != pair_bits) {
        std::cerr << "Invalid fixed-nnz RANK config: pair_bits=" << pair_bits
                  << " chunk_words=" << chunk_words
                  << " m=" << delta_bits
                  << " n=" << value_bits
                  << std::endl;
        return RETURN_ERROR;
    }

    std::vector<word_t> stream;
    std::vector<size_t> offsets;
    std::vector<index_t> warp_start_rows;
    std::vector<index_t> delta_decode_table;
    std::vector<value_t> value_decode_table;
    const auto compression_start = steady_clock_t::now();
    CHECK_CALL(prepare_rank_fixed_matrix(
        header,
        row_lengths,
        csr_row_ptr,
        coo_col_ind,
        coo_val,
        size,
        stream,
        offsets,
        warp_start_rows,
        delta_decode_table,
        value_decode_table,
        pair_bits,
        chunk_words,
        delta_bits,
        value_bits,
        &rank_stats.escape_bytes,
        &rank_stats.delta_escape_bytes,
        &rank_stats.value_escape_bytes,
        &rank_stats
    ));
    compression_time_seconds = elapsed_seconds(compression_start);
    rank_stats.selected_config = "CSR-dtANS_RANK_FIXED" + std::to_string(pair_bits)
        + "_W" + std::to_string(chunk_words)
        + "_M" + std::to_string(delta_bits)
        + "_N" + std::to_string(value_bits);
    if (block_threads != 0) rank_stats.selected_config += "_B" + std::to_string(block_threads);

    rank_fixed_spmat_t rank_fixed_mat;
    CHECK_CALL(create_rank_fixed_matrix(
        rank_fixed_mat,
        stream,
        offsets,
        csr_row_ptr,
        warp_start_rows,
        delta_decode_table,
        value_decode_table,
        header.nrows,
        pair_bits,
        delta_bits,
        value_bits,
        chunk_words
    ));

    value_t *d_vec, *d_res, *d_scratch_res;
    CHECK_CALL(copy_vector_to_device(d_vec, vec));
    CHECK_CALL(copy_vector_to_device(d_res, res));
    CHECK_CALL(copy_vector_to_device(d_scratch_res, res));

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CALL(rank_fixed_spmat_vec_mul_kernel_benchmark(rank_fixed_mat, d_vec, d_res, d_scratch_res, runs, kernel_time_seconds, block_threads));
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CALL(destroy_rank_fixed_matrix(rank_fixed_mat));
    CHECK_CUDA(cudaFree(d_vec));
    CHECK_CUDA(cudaFree(d_res));
    CHECK_CUDA(cudaFree(d_scratch_res));

    return 0;
}

int benchmark_rank_fixed(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, rank8_compression_stats_t& rank_stats, word_t pair_bits, word_t chunk_words, word_t delta_bits, word_t value_bits, const word_t block_threads = 0) {
    if (delta_bits != RANK_AUTO_BITS || value_bits != RANK_AUTO_BITS) {
        return benchmark_rank_fixed_fixed_config(
            alpha,
            beta,
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            res,
            size,
            runs,
            kernel_time_seconds,
            compression_time_seconds,
            rank_stats,
            pair_bits,
            chunk_words,
            delta_bits,
            value_bits,
            block_threads
        );
    }

    bool has_best = false;
    size_t best_size = (size_t)-1;
    double best_kernel_time_seconds = -1.0;
    double best_cold_start_seconds = -1.0;
    double best_single_compression_time_seconds = -1.0;
    rank8_compression_stats_t best_stats;
    const auto tuning_start = steady_clock_t::now();
    const bool outer_cutoff_enabled = benchmark_runtime_has_cutoff();
    const double outer_cutoff_seconds = benchmark_runtime_cutoff_seconds();

    for (word_t candidate_delta_bits = 0; candidate_delta_bits <= pair_bits; candidate_delta_bits++) {
        const word_t candidate_value_bits = pair_bits - candidate_delta_bits;
        const std::string candidate_config = "CSR-dtANS_RANK_FIXED" + std::to_string(pair_bits)
            + "_W" + std::to_string(chunk_words)
            + "_M" + std::to_string(candidate_delta_bits)
            + "_N" + std::to_string(candidate_value_bits)
            + (block_threads != 0 ? "_B" + std::to_string(block_threads) : "");

        std::vector<value_t> candidate_res = res;
        size_t candidate_size = (size_t)-1;
        double candidate_kernel_time_seconds = -1.0;
        double candidate_compression_time_seconds = -1.0;
        rank8_compression_stats_t candidate_stats;

        set_benchmark_search_cutoffs(outer_cutoff_enabled, outer_cutoff_seconds, has_best, best_kernel_time_seconds, runs);
        benchmark_runtime_clear_cold_start_seconds();
        const int status = benchmark_rank_fixed_fixed_config(
            alpha,
            beta,
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            candidate_res,
            candidate_size,
            runs,
            candidate_kernel_time_seconds,
            candidate_compression_time_seconds,
            candidate_stats,
            pair_bits,
            chunk_words,
            candidate_delta_bits,
            candidate_value_bits,
            block_threads
        );
        const double candidate_cold_start_seconds = benchmark_runtime_cold_start_seconds();
        restore_benchmark_outer_cutoff(outer_cutoff_enabled, outer_cutoff_seconds);

        if (status != RETURN_SUCCESS || candidate_kernel_time_seconds <= 0 || candidate_size == (size_t)-1) {
            std::cerr << "Fixed-nnz RANK measured candidate " << candidate_config
                      << " failed or produced invalid timing." << std::endl;
            reset_cuda_after_failed_algorithm(candidate_config);
            continue;
        }

        std::cerr << "Fixed-nnz RANK measured candidate " << candidate_config
                  << " kernel_s=" << candidate_kernel_time_seconds
                  << " compress_s=" << candidate_compression_time_seconds
                  << " size_bytes=" << candidate_size
                  << " base_128B_ops=" << candidate_stats.packed_warp_ops
                  << " escape_128B_ops=" << candidate_stats.escape_warp_ops
                  << " total_128B_est=" << candidate_stats.selection_score
                  << std::endl;

        const bool better = !has_best
            || candidate_kernel_time_seconds < best_kernel_time_seconds
            || (candidate_kernel_time_seconds == best_kernel_time_seconds && candidate_size < best_size);
        if (better) {
            has_best = true;
            best_size = candidate_size;
            best_kernel_time_seconds = candidate_kernel_time_seconds;
            best_cold_start_seconds = candidate_cold_start_seconds;
            best_single_compression_time_seconds = candidate_compression_time_seconds;
            best_stats = candidate_stats;
        }
    }

    if (!has_best) {
        std::cerr << "Fixed-nnz RANK" << pair_bits
                  << " W" << chunk_words
                  << " measured auto-tune failed: no m/n config completed successfully." << std::endl;
        return RETURN_ERROR;
    }

    size = best_size;
    kernel_time_seconds = best_kernel_time_seconds;
    benchmark_runtime_set_cold_start_seconds(best_cold_start_seconds);
    compression_time_seconds = elapsed_seconds(tuning_start);
    rank_stats = best_stats;
    std::cerr << "Fixed-nnz RANK" << pair_bits
              << " W" << chunk_words
              << " measured auto selected " << rank_stats.selected_config
              << " kernel_s=" << kernel_time_seconds
              << " selected_compress_s=" << best_single_compression_time_seconds
              << " total_tune_s=" << compression_time_seconds
              << " size_bytes=" << size
              << std::endl;
    return RETURN_SUCCESS;
}

int benchmark_rank_row_group_fixed_config(
    value_t alpha,
    value_t beta,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    const std::vector<value_t>& vec,
    std::vector<value_t>& res,
    size_t& size,
    const size_t runs,
    double& kernel_time_seconds,
    double& compression_time_seconds,
    rank8_compression_stats_t& rank_stats,
    word_t pair_bits,
    word_t delta_bits,
    word_t value_bits,
    const bool block_row,
    const word_t block_threads = 0
) {
    (void)alpha;
    (void)beta;
    CudaContext context;
    if (delta_bits == RANK_AUTO_BITS || value_bits == RANK_AUTO_BITS || delta_bits + value_bits != pair_bits) {
        std::cerr << "Invalid rank row-group config: pair_bits=" << pair_bits
                  << " m=" << delta_bits
                  << " n=" << value_bits
                  << std::endl;
        return RETURN_ERROR;
    }

    std::vector<word_t> stream;
    std::vector<size_t> offsets;
    std::vector<index_t> delta_decode_table;
    std::vector<value_t> value_decode_table;
    const auto compression_start = steady_clock_t::now();
    if (block_row) {
        CHECK_CALL(prepare_rank_block_row_matrix(
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            size,
            stream,
            offsets,
            delta_decode_table,
            value_decode_table,
            pair_bits,
            delta_bits,
            value_bits,
            &rank_stats.escape_bytes,
            &rank_stats.delta_escape_bytes,
            &rank_stats.value_escape_bytes,
            &rank_stats
        ));
    } else {
        CHECK_CALL(prepare_rank_warp_row_matrix(
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            size,
            stream,
            offsets,
            delta_decode_table,
            value_decode_table,
            pair_bits,
            delta_bits,
            value_bits,
            &rank_stats.escape_bytes,
            &rank_stats.delta_escape_bytes,
            &rank_stats.value_escape_bytes,
            &rank_stats
        ));
    }
    compression_time_seconds = elapsed_seconds(compression_start);
    const std::string prefix = block_row ? "CSR-dtANS_RANK_BLOCK" : "CSR-dtANS_RANK_WARP";
    rank_stats.selected_config = prefix + std::to_string(pair_bits)
        + "_M" + std::to_string(delta_bits)
        + "_N" + std::to_string(value_bits);
    if (!block_row && block_threads != 0) rank_stats.selected_config += "_B" + std::to_string(block_threads);

    value_t *d_vec, *d_res, *d_scratch_res;
    CHECK_CALL(copy_vector_to_device(d_vec, vec));
    CHECK_CALL(copy_vector_to_device(d_res, res));
    CHECK_CALL(copy_vector_to_device(d_scratch_res, res));

    if (block_row) {
        rank_block_row_spmat_t mat;
        CHECK_CALL(create_rank_block_row_matrix(
            mat,
            stream,
            offsets,
            csr_row_ptr,
            delta_decode_table,
            value_decode_table,
            header.nrows,
            pair_bits,
            delta_bits,
            value_bits
        ));
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CALL(rank_block_row_spmat_vec_mul_kernel_benchmark(mat, d_vec, d_res, d_scratch_res, runs, kernel_time_seconds));
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CALL(destroy_rank_block_row_matrix(mat));
    } else {
        rank_warp_row_spmat_t mat;
        CHECK_CALL(create_rank_warp_row_matrix(
            mat,
            stream,
            offsets,
            csr_row_ptr,
            delta_decode_table,
            value_decode_table,
            header.nrows,
            pair_bits,
            delta_bits,
            value_bits
        ));
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CALL(rank_warp_row_spmat_vec_mul_kernel_benchmark(mat, d_vec, d_res, d_scratch_res, runs, kernel_time_seconds, block_threads));
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CALL(destroy_rank_warp_row_matrix(mat));
    }

    CHECK_CUDA(cudaFree(d_vec));
    CHECK_CUDA(cudaFree(d_res));
    CHECK_CUDA(cudaFree(d_scratch_res));
    return RETURN_SUCCESS;
}

int benchmark_rank_row_group(
    value_t alpha,
    value_t beta,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    const std::vector<value_t>& vec,
    std::vector<value_t>& res,
    size_t& size,
    const size_t runs,
    double& kernel_time_seconds,
    double& compression_time_seconds,
    rank8_compression_stats_t& rank_stats,
    word_t pair_bits,
    word_t delta_bits,
    word_t value_bits,
    const bool block_row,
    const word_t block_threads = 0
) {
    if (delta_bits != RANK_AUTO_BITS || value_bits != RANK_AUTO_BITS) {
        return benchmark_rank_row_group_fixed_config(
            alpha,
            beta,
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            res,
            size,
            runs,
            kernel_time_seconds,
            compression_time_seconds,
            rank_stats,
            pair_bits,
            delta_bits,
            value_bits,
            block_row,
            block_threads
        );
    }

    bool has_best = false;
    size_t best_size = (size_t)-1;
    double best_kernel_time_seconds = -1.0;
    double best_cold_start_seconds = -1.0;
    double best_single_compression_time_seconds = -1.0;
    rank8_compression_stats_t best_stats;
    const auto tuning_start = steady_clock_t::now();
    const bool outer_cutoff_enabled = benchmark_runtime_has_cutoff();
    const double outer_cutoff_seconds = benchmark_runtime_cutoff_seconds();
    const std::string family = block_row ? "Block-row RANK" : "Warp-row RANK";

    for (word_t candidate_delta_bits = 0; candidate_delta_bits <= pair_bits; candidate_delta_bits++) {
        const word_t candidate_value_bits = pair_bits - candidate_delta_bits;
        std::vector<value_t> candidate_res = res;
        size_t candidate_size = (size_t)-1;
        double candidate_kernel_time_seconds = -1.0;
        double candidate_compression_time_seconds = -1.0;
        rank8_compression_stats_t candidate_stats;

        set_benchmark_search_cutoffs(outer_cutoff_enabled, outer_cutoff_seconds, has_best, best_kernel_time_seconds, runs);
        benchmark_runtime_clear_cold_start_seconds();
        const int status = benchmark_rank_row_group_fixed_config(
            alpha,
            beta,
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            candidate_res,
            candidate_size,
            runs,
            candidate_kernel_time_seconds,
            candidate_compression_time_seconds,
            candidate_stats,
            pair_bits,
            candidate_delta_bits,
            candidate_value_bits,
            block_row,
            block_threads
        );
        const double candidate_cold_start_seconds = benchmark_runtime_cold_start_seconds();
        restore_benchmark_outer_cutoff(outer_cutoff_enabled, outer_cutoff_seconds);

        if (status != RETURN_SUCCESS || candidate_kernel_time_seconds <= 0 || candidate_size == (size_t)-1) {
            std::cerr << family << pair_bits << " measured candidate m="
                      << candidate_delta_bits << " failed or produced invalid timing." << std::endl;
            reset_cuda_after_failed_algorithm(candidate_stats.selected_config.empty() ? family : candidate_stats.selected_config);
            continue;
        }

        std::cerr << family << pair_bits << " measured candidate "
                  << candidate_stats.selected_config
                  << " kernel_s=" << candidate_kernel_time_seconds
                  << " compress_s=" << candidate_compression_time_seconds
                  << " size_bytes=" << candidate_size
                  << " base_128B_ops=" << candidate_stats.packed_warp_ops
                  << " escape_128B_ops=" << candidate_stats.escape_warp_ops
                  << " total_128B_est=" << candidate_stats.selection_score
                  << std::endl;

        const bool better = !has_best
            || candidate_kernel_time_seconds < best_kernel_time_seconds
            || (candidate_kernel_time_seconds == best_kernel_time_seconds && candidate_size < best_size);
        if (better) {
            has_best = true;
            best_size = candidate_size;
            best_kernel_time_seconds = candidate_kernel_time_seconds;
            best_cold_start_seconds = candidate_cold_start_seconds;
            best_single_compression_time_seconds = candidate_compression_time_seconds;
            best_stats = candidate_stats;
        }
    }

    if (!has_best) {
        std::cerr << family << pair_bits
                  << " measured auto-tune failed: no m/n config completed successfully." << std::endl;
        return RETURN_ERROR;
    }

    size = best_size;
    kernel_time_seconds = best_kernel_time_seconds;
    benchmark_runtime_set_cold_start_seconds(best_cold_start_seconds);
    compression_time_seconds = elapsed_seconds(tuning_start);
    rank_stats = best_stats;
    std::cerr << family << pair_bits << " measured auto selected "
              << rank_stats.selected_config
              << " kernel_s=" << kernel_time_seconds
              << " selected_compress_s=" << best_single_compression_time_seconds
              << " total_tune_s=" << compression_time_seconds
              << " size_bytes=" << size
              << std::endl;
    return RETURN_SUCCESS;
}

int benchmark_rank_row_delta(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, rank8_compression_stats_t& rank_stats, word_t pair_bits, word_t rows_per_warp, word_t delta_bits, word_t value_bits, const word_t block_threads = 0) {
    (void)alpha;
    (void)beta;
    CudaContext context;

    std::vector<word_t> stream;
    std::vector<size_t> offsets;
    std::vector<index_t> group_nnz;
    std::vector<index_t> delta_decode_table;
    std::vector<value_t> value_decode_table;
    const auto compression_start = steady_clock_t::now();
    CHECK_CALL(prepare_rank_row_delta_matrix(
        header,
        csr_row_ptr,
        coo_col_ind,
        coo_val,
        size,
        stream,
        offsets,
        group_nnz,
        delta_decode_table,
        value_decode_table,
        pair_bits,
        rows_per_warp,
        delta_bits,
        value_bits,
        &rank_stats.escape_bytes,
        &rank_stats.delta_escape_bytes,
        &rank_stats.value_escape_bytes,
        &rank_stats
    ));
    compression_time_seconds = elapsed_seconds(compression_start);
    rank_stats.selected_config = "CSR-dtANS_RANK_ROWDELTA" + std::to_string(pair_bits)
        + "_C" + std::to_string(rows_per_warp)
        + "_M" + std::to_string(delta_bits)
        + "_N" + std::to_string(value_bits);
    if (block_threads != 0) rank_stats.selected_config += "_B" + std::to_string(block_threads);

    rank_row_delta_spmat_t rank_row_delta_mat;
    CHECK_CALL(create_rank_row_delta_matrix(
        rank_row_delta_mat,
        stream,
        offsets,
        group_nnz,
        delta_decode_table,
        value_decode_table,
        header.nrows,
        pair_bits,
        delta_bits,
        value_bits,
        rows_per_warp
    ));

    value_t *d_vec, *d_res, *d_scratch_res;
    CHECK_CALL(copy_vector_to_device(d_vec, vec));
    CHECK_CALL(copy_vector_to_device(d_res, res));
    CHECK_CALL(copy_vector_to_device(d_scratch_res, res));

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CALL(rank_row_delta_spmat_vec_mul_kernel_benchmark(rank_row_delta_mat, d_vec, d_res, d_scratch_res, runs, kernel_time_seconds, block_threads));
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CALL(destroy_rank_row_delta_matrix(rank_row_delta_mat));
    CHECK_CUDA(cudaFree(d_vec));
    CHECK_CUDA(cudaFree(d_res));
    CHECK_CUDA(cudaFree(d_scratch_res));
    return RETURN_SUCCESS;
}

bool rank8_candidate_is_better(
    const rank8_compression_stats_t& candidate_stats,
    const size_t candidate_size,
    const bool has_best,
    const rank8_compression_stats_t& best_stats,
    const size_t best_size
) {
    if (!has_best) return true;
    if (candidate_stats.model_score != best_stats.model_score) {
        return candidate_stats.model_score < best_stats.model_score;
    }
    if (candidate_stats.selection_score != best_stats.selection_score) {
        return candidate_stats.selection_score < best_stats.selection_score;
    }
    if (candidate_stats.escape_warp_ops != best_stats.escape_warp_ops) {
        return candidate_stats.escape_warp_ops < best_stats.escape_warp_ops;
    }
    if (candidate_size != best_size) return candidate_size < best_size;
    return candidate_stats.pair_bits < best_stats.pair_bits;
}

size_t ceil_div_size_t(const size_t value, const size_t divisor) {
    return (value + divisor - 1) / divisor;
}

size_t model_saturating_add(const size_t a, const size_t b) {
    const size_t max_value = std::numeric_limits<size_t>::max();
    if (max_value - a < b) return max_value;
    return a + b;
}

size_t model_saturating_mul(const size_t a, const size_t b) {
    const size_t max_value = std::numeric_limits<size_t>::max();
    if (a != 0 && b > max_value / a) return max_value;
    return a * b;
}

size_t model_weight(const char* const env_name, const size_t fallback) {
    const char* const env_value = std::getenv(env_name);
    if (!env_value || env_value[0] == '\0') return fallback;

    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(env_value, &end, 10);
    if (end == env_value) return fallback;
    return (size_t)parsed;
}

double env_double(const char* const env_name, const double fallback, const double min_value, const double max_value) {
    const char* const env_value = std::getenv(env_name);
    if (!env_value || env_value[0] == '\0') return fallback;

    char* end = nullptr;
    const double parsed = std::strtod(env_value, &end);
    if (end == env_value || !std::isfinite(parsed)) return fallback;
    return std::min(max_value, std::max(min_value, parsed));
}

size_t env_size_t(const char* const env_name, const size_t fallback, const size_t min_value, const size_t max_value) {
    const size_t parsed = model_weight(env_name, fallback);
    return std::min(max_value, std::max(min_value, parsed));
}

bool env_flag_enabled(const char* const env_name) {
    const char* const env_value = std::getenv(env_name);
    if (!env_value || env_value[0] == '\0') return false;
    const std::string value = env_value;
    return value == "1" || value == "true" || value == "TRUE" || value == "on" || value == "ON" || value == "yes" || value == "YES";
}

bool env_flag_explicitly_disabled(const char* const env_name) {
    const char* const env_value = std::getenv(env_name);
    if (!env_value || env_value[0] == '\0') return false;
    const std::string value = env_value;
    return value == "0" || value == "false" || value == "FALSE" || value == "off" || value == "OFF" || value == "no" || value == "NO";
}

size_t benchmark_search_measured_runs(const size_t runs) {
    return 1 + runs;
}

double benchmark_first_run_cutoff_seconds(
    const double best_kernel_time_seconds,
    const size_t runs
) {
    if (best_kernel_time_seconds <= 0.0) return 0.0;
    const double measured_runs = (double)benchmark_search_measured_runs(runs);
    const double best_avg_seconds = best_kernel_time_seconds / measured_runs;
    const double slowdown = env_double("CSR_DTANS_BEST_FIRST_RUN_SLOWDOWN", 1.50, 1.0, 1000.0);
    const double slack_us = env_double("CSR_DTANS_BEST_FIRST_RUN_SLACK_US", 2.0, 0.0, 1000000.0);
    return best_avg_seconds * slowdown + slack_us * 1e-6;
}

void set_benchmark_search_cutoffs(
    const bool outer_enabled,
    const double outer_seconds,
    const bool local_enabled,
    const double local_seconds,
    const size_t runs
) {
    set_benchmark_cutoff_min(outer_enabled, outer_seconds, local_enabled, local_seconds);

    if (env_flag_explicitly_disabled("CSR_DTANS_BEST_FIRST_RUN_PRUNE")) {
        benchmark_runtime_clear_first_run_cutoff();
        return;
    }

    double first_run_cutoff = std::numeric_limits<double>::infinity();
    bool has_first_run_cutoff = false;
    if (outer_enabled && outer_seconds > 0.0) {
        first_run_cutoff = std::min(first_run_cutoff, benchmark_first_run_cutoff_seconds(outer_seconds, runs));
        has_first_run_cutoff = true;
    }
    if (local_enabled && local_seconds > 0.0) {
        first_run_cutoff = std::min(first_run_cutoff, benchmark_first_run_cutoff_seconds(local_seconds, runs));
        has_first_run_cutoff = true;
    }
    if (has_first_run_cutoff) {
        benchmark_runtime_set_first_run_cutoff_seconds(first_run_cutoff);
    } else {
        benchmark_runtime_clear_first_run_cutoff();
    }
}

void restore_benchmark_outer_cutoff(
    const bool outer_enabled,
    const double outer_seconds
) {
    set_benchmark_cutoff_min(outer_enabled, outer_seconds, false, 0.0);
    benchmark_runtime_clear_first_run_cutoff();
}

struct rank_candidate_matrix_features_t {
    size_t nrows = 0;
    size_t nnz = 0;
    size_t min_row = 0;
    size_t max_row = 0;
    size_t empty_rows = 0;
    size_t rows_le_1 = 0;
    size_t rows_le_2 = 0;
    size_t rows_le_4 = 0;
    size_t rows_le_8 = 0;
    size_t rows_le_16 = 0;
    size_t rows_le_32 = 0;
    double avg_row = 0.0;
    double max_to_avg = 0.0;
    double row_stddev = 0.0;
    double row_cv = 0.0;
    double short4_ratio = 0.0;
};

rank_candidate_matrix_features_t analyze_rank_candidate_matrix(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const size_t nnz
) {
    rank_candidate_matrix_features_t features;
    features.nrows = (size_t)header.nrows;
    features.nnz = nnz;
    features.min_row = features.nrows == 0 ? 0 : std::numeric_limits<size_t>::max();

    for (const index_t row_length : row_lengths) {
        const size_t length = (size_t)row_length;
        features.min_row = std::min(features.min_row, length);
        features.max_row = std::max(features.max_row, length);
        if (length == 0) features.empty_rows++;
        if (length <= 1) features.rows_le_1++;
        if (length <= 2) features.rows_le_2++;
        if (length <= 4) features.rows_le_4++;
        if (length <= 8) features.rows_le_8++;
        if (length <= 16) features.rows_le_16++;
        if (length <= 32) features.rows_le_32++;
    }

    if (features.nrows != 0) {
        features.avg_row = (double)features.nnz / (double)features.nrows;
        features.short4_ratio = (double)features.rows_le_4 / (double)features.nrows;
        if (features.avg_row > 0.0) {
            features.max_to_avg = (double)features.max_row / features.avg_row;
        }

        double variance = 0.0;
        for (const index_t row_length : row_lengths) {
            const double diff = (double)row_length - features.avg_row;
            variance += diff * diff;
        }
        variance /= (double)features.nrows;
        features.row_stddev = std::sqrt(variance);
        if (features.avg_row > 0.0) {
            features.row_cv = features.row_stddev / features.avg_row;
        }
    }
    if (features.min_row == std::numeric_limits<size_t>::max()) features.min_row = 0;
    return features;
}

struct rank_candidate_prune_decision_t {
    bool keep = true;
    size_t score = 0;
    std::string reason;
};

size_t rank_candidate_pairs_per_word(const word_t pair_bits) {
    return pair_bits == 0 ? 1 : (32 / (size_t)pair_bits);
}

size_t rank_candidate_abs_diff(const size_t a, const size_t b) {
    return a > b ? a - b : b - a;
}

size_t rank_candidate_scaled_double(const double value, const double scale) {
    if (value <= 0.0 || scale <= 0.0) return 0;
    const double scaled = value * scale;
    const double max_value = (double)std::numeric_limits<size_t>::max();
    if (scaled >= max_value) return std::numeric_limits<size_t>::max();
    return (size_t)scaled;
}

size_t rank_candidate_target_row_elems(const rank_candidate_matrix_features_t& features) {
    if (features.avg_row <= 2.0) return 8;
    if (features.avg_row <= 4.0) return 16;
    if (features.avg_row <= 8.0) return 24;
    return 32;
}

size_t rank_candidate_target_fixed_elems(const rank_candidate_matrix_features_t& features) {
    if (features.avg_row <= 2.0) return 16;
    if (features.avg_row <= 4.0) return 32;
    if (features.avg_row <= 8.0) return 64;
    if (features.avg_row <= 16.0) return 64;
    return 128;
}

size_t rank_candidate_pair_bits_order_score(const word_t pair_bits) {
    switch (pair_bits) {
        case 8: return 0;
        case 16: return 1;
        case 4: return 2;
        case 32: return 3;
        case 2: return 4;
        case 1: return 5;
        case 0: return 6;
        default: return 16;
    }
}

struct rank_candidate_policy_thresholds_t {
    double alpha1 = 2.0;
    double alpha2 = 64.0;
    double alpha3 = 256.0;
    double beta = 16.0;
    double gamma = 2.0;
};

rank_candidate_policy_thresholds_t rank_candidate_policy_thresholds() {
    rank_candidate_policy_thresholds_t thresholds;
    thresholds.alpha1 = env_double("CSR_DTANS_PRUNE_ALPHA1", 2.0, 1.0, 64.0);
    thresholds.alpha2 = env_double("CSR_DTANS_PRUNE_ALPHA2", 64.0, thresholds.alpha1, 4096.0);
    thresholds.alpha3 = env_double("CSR_DTANS_PRUNE_ALPHA3", 256.0, thresholds.alpha2, 65536.0);
    thresholds.beta = env_double("CSR_DTANS_PRUNE_LONGTAIL_RATIO", 16.0, 1.0, 1000000.0);
    thresholds.gamma = env_double("CSR_DTANS_PRUNE_CV", 2.0, 0.0, 1000000.0);
    return thresholds;
}

enum class rank_candidate_policy_t {
    row_multi,
    row_scalar,
    warp_vector,
    block_stream,
    fixed_chunk
};

rank_candidate_policy_t rank_candidate_policy_for_matrix(
    const rank_candidate_matrix_features_t& features,
    const rank_candidate_policy_thresholds_t& thresholds
) {
    if (features.max_to_avg >= thresholds.beta || features.row_cv >= thresholds.gamma) {
        return rank_candidate_policy_t::fixed_chunk;
    }
    if (features.avg_row <= thresholds.alpha1) return rank_candidate_policy_t::row_multi;
    if (features.avg_row <= thresholds.alpha2) return rank_candidate_policy_t::row_scalar;
    if (features.avg_row <= thresholds.alpha3) return rank_candidate_policy_t::warp_vector;
    return rank_candidate_policy_t::block_stream;
}

const char* rank_candidate_policy_name(const rank_candidate_policy_t policy) {
    switch (policy) {
        case rank_candidate_policy_t::row_multi: return "ROW_MULTI";
        case rank_candidate_policy_t::row_scalar: return "ROW_SCALAR";
        case rank_candidate_policy_t::warp_vector: return "WARP_VECTOR";
        case rank_candidate_policy_t::block_stream: return "BLOCK_STREAM";
        case rank_candidate_policy_t::fixed_chunk: return "FIXED_CHUNK";
    }
    return "UNKNOWN";
}

size_t rank_candidate_default_row_limit(const rank_candidate_matrix_features_t& features) {
    if (features.avg_row <= 4.0) return 64;
    if (features.avg_row <= 8.0) return 80;
    if (features.avg_row <= 16.0) return 96;
    return 128;
}

size_t rank_candidate_default_fixed_limit(const rank_candidate_matrix_features_t& features) {
    if (features.avg_row <= 2.0) return 64;
    if (features.avg_row <= 4.0) return 128;
    if (features.avg_row <= 8.0) return 256;
    return 512;
}

rank_candidate_prune_decision_t rank_candidate_score_row(
    const rank_candidate_matrix_features_t& features,
    const word_t pair_bits,
    const word_t rows_per_thread
) {
    rank_candidate_prune_decision_t decision;
    const rank_candidate_policy_thresholds_t thresholds = rank_candidate_policy_thresholds();
    const rank_candidate_policy_t policy = rank_candidate_policy_for_matrix(features, thresholds);
    const double avg_elems_per_thread = features.avg_row * (double)rows_per_thread;
    const size_t avg_elems_scaled = rank_candidate_scaled_double(avg_elems_per_thread, 1.0);
    const size_t target = rank_candidate_target_row_elems(features);
    const size_t row_limit = env_size_t(
        "CSR_DTANS_PRUNE_ROW_MAX_AVG_ELEMS",
        rank_candidate_default_row_limit(features),
        1,
        4096
    );

    if (rows_per_thread > 2 && avg_elems_per_thread > (double)row_limit) {
        decision.keep = false;
        decision.reason = "row avg elems/thread " + std::to_string((size_t)avg_elems_per_thread)
            + " > limit " + std::to_string(row_limit);
    } else if (rows_per_thread > 2 && features.avg_row >= 32.0) {
        decision.keep = false;
        decision.reason = "long rows: avg_row " + std::to_string((size_t)features.avg_row)
            + " with R" + std::to_string(rows_per_thread);
    }

    const size_t logical_threads = rows_per_thread == 0
        ? features.nrows
        : ceil_div_size_t(features.nrows, rows_per_thread);
    size_t score = 0;
    switch (policy) {
        case rank_candidate_policy_t::row_multi:
            score = rows_per_thread > 1 ? 0 : 60000;
            break;
        case rank_candidate_policy_t::row_scalar:
            score = rows_per_thread == 1 ? 0 : 50000;
            break;
        case rank_candidate_policy_t::warp_vector:
            score = 180000;
            break;
        case rank_candidate_policy_t::block_stream:
            score = 300000;
            break;
        case rank_candidate_policy_t::fixed_chunk:
            score = 260000;
            break;
    }
    score = model_saturating_add(score, logical_threads);
    score = model_saturating_add(score, model_saturating_mul(rank_candidate_abs_diff(avg_elems_scaled, target), 1000));
    score = model_saturating_add(score, model_saturating_mul(rank_candidate_pair_bits_order_score(pair_bits), 200));
    if (features.max_to_avg >= 16.0) {
        score = model_saturating_add(score, model_saturating_mul((size_t)rows_per_thread, 5000));
    }
    decision.score = score;
    return decision;
}

rank_candidate_prune_decision_t rank_candidate_score_fixed(
    const rank_candidate_matrix_features_t& features,
    const word_t pair_bits,
    const word_t chunk_words
) {
    rank_candidate_prune_decision_t decision;
    const rank_candidate_policy_thresholds_t thresholds = rank_candidate_policy_thresholds();
    const rank_candidate_policy_t policy = rank_candidate_policy_for_matrix(features, thresholds);
    const size_t elements_per_thread = pair_bits == 0
        ? (size_t)chunk_words
        : (size_t)chunk_words * rank_candidate_pairs_per_word(pair_bits);
    const size_t fixed_limit = env_size_t(
        "CSR_DTANS_PRUNE_FIXED_MAX_ELEMS",
        rank_candidate_default_fixed_limit(features),
        1,
        8192
    );

    if (elements_per_thread > fixed_limit) {
        decision.keep = false;
        decision.reason = "fixed elems/thread " + std::to_string(elements_per_thread)
            + " > limit " + std::to_string(fixed_limit);
    }

    const size_t target = rank_candidate_target_fixed_elems(features);
    const size_t chunk_count = elements_per_thread == 0
        ? features.nnz
        : ceil_div_size_t(features.nnz, elements_per_thread);
    size_t score = 250000;
    switch (policy) {
        case rank_candidate_policy_t::row_multi:
            score = 180000;
            break;
        case rank_candidate_policy_t::row_scalar:
            score = 220000;
            break;
        case rank_candidate_policy_t::warp_vector:
            score = 140000;
            break;
        case rank_candidate_policy_t::block_stream:
            score = 90000;
            break;
        case rank_candidate_policy_t::fixed_chunk:
            score = 0;
            break;
    }
    score = model_saturating_add(score, chunk_count);
    score = model_saturating_add(score, model_saturating_mul(rank_candidate_abs_diff(elements_per_thread, target), 1200));
    score = model_saturating_add(score, model_saturating_mul(rank_candidate_pair_bits_order_score(pair_bits), 200));
    if (features.avg_row > 0.0 && elements_per_thread > (size_t)(features.avg_row * 16.0)) {
        score = model_saturating_add(score, elements_per_thread * 50);
    }
    decision.score = score;
    return decision;
}

rank_candidate_prune_decision_t rank_candidate_score_warp_row(
    const rank_candidate_matrix_features_t& features,
    const word_t pair_bits
) {
    rank_candidate_prune_decision_t decision;
    const rank_candidate_policy_thresholds_t thresholds = rank_candidate_policy_thresholds();
    const rank_candidate_policy_t policy = rank_candidate_policy_for_matrix(features, thresholds);
    const size_t ppw = rank_candidate_pairs_per_word(pair_bits);
    const double elems_per_warp_round = (double)WARP_SIZE * (double)ppw;
    const size_t approx_rounds_per_row = std::max<size_t>(
        1,
        (size_t)std::ceil(features.avg_row / std::max(1.0, elems_per_warp_round))
    );

    if (features.avg_row <= thresholds.alpha1 && features.max_row <= 4) {
        decision.keep = false;
        decision.reason = "very short rows: warp-per-row wastes lanes";
    }

    size_t score = 220000;
    switch (policy) {
        case rank_candidate_policy_t::row_multi:
            score = 180000;
            break;
        case rank_candidate_policy_t::row_scalar:
            score = 90000;
            break;
        case rank_candidate_policy_t::warp_vector:
            score = 0;
            break;
        case rank_candidate_policy_t::block_stream:
            score = 80000;
            break;
        case rank_candidate_policy_t::fixed_chunk:
            score = 160000;
            break;
    }

    score = model_saturating_add(score, model_saturating_mul(features.nrows * approx_rounds_per_row, WARP_SIZE));
    score = model_saturating_add(score, model_saturating_mul(rank_candidate_pair_bits_order_score(pair_bits), 200));
    if (features.row_cv >= thresholds.gamma) {
        score = model_saturating_add(score, 80000);
    }
    decision.score = score;
    return decision;
}

rank_candidate_prune_decision_t rank_candidate_score_block_row(
    const rank_candidate_matrix_features_t& features,
    const word_t pair_bits
) {
    rank_candidate_prune_decision_t decision;
    const rank_candidate_policy_thresholds_t thresholds = rank_candidate_policy_thresholds();
    const rank_candidate_policy_t policy = rank_candidate_policy_for_matrix(features, thresholds);
    const size_t ppw = rank_candidate_pairs_per_word(pair_bits);
    const double elems_per_block_round = 256.0 * (double)ppw;
    const size_t approx_rounds_per_row = std::max<size_t>(
        1,
        (size_t)std::ceil(features.avg_row / std::max(1.0, elems_per_block_round))
    );

    if (features.avg_row <= 8.0 && features.max_row <= (size_t)WARP_SIZE) {
        decision.keep = false;
        decision.reason = "short rows: block-per-row wastes block lanes";
    }

    size_t score = 360000;
    switch (policy) {
        case rank_candidate_policy_t::row_multi:
            score = 420000;
            break;
        case rank_candidate_policy_t::row_scalar:
            score = 320000;
            break;
        case rank_candidate_policy_t::warp_vector:
            score = 120000;
            break;
        case rank_candidate_policy_t::block_stream:
            score = 0;
            break;
        case rank_candidate_policy_t::fixed_chunk:
            score = 180000;
            break;
    }

    score = model_saturating_add(score, model_saturating_mul(features.nrows * approx_rounds_per_row, 256));
    score = model_saturating_add(score, model_saturating_mul(rank_candidate_pair_bits_order_score(pair_bits), 200));
    if (features.max_row >= (size_t)thresholds.alpha3) {
        score = model_saturating_add(score, 20000);
    }
    decision.score = score;
    return decision;
}

rank_candidate_prune_decision_t rank_candidate_score_sell(
    const rank_candidate_matrix_features_t& features,
    const word_t pair_bits,
    const word_t slice_size
) {
    rank_candidate_prune_decision_t decision;
    const rank_candidate_policy_thresholds_t thresholds = rank_candidate_policy_thresholds();
    const rank_candidate_policy_t policy = rank_candidate_policy_for_matrix(features, thresholds);
    const size_t ppw = rank_candidate_pairs_per_word(pair_bits);
    const double width_estimate = std::max(1.0, features.avg_row + features.row_stddev);
    const double padded_slots = std::max(1.0, width_estimate * (double)slice_size);
    const double useful_slots = std::max(1.0, features.avg_row * (double)slice_size);
    const double padding_ratio = std::max(0.0, padded_slots / useful_slots - 1.0);

    size_t score = 140000;
    switch (policy) {
        case rank_candidate_policy_t::row_multi:
            score = 90000;
            break;
        case rank_candidate_policy_t::row_scalar:
            score = 70000;
            break;
        case rank_candidate_policy_t::warp_vector:
            score = 30000;
            break;
        case rank_candidate_policy_t::block_stream:
            score = 80000;
            break;
        case rank_candidate_policy_t::fixed_chunk:
            score = 120000;
            break;
    }

    if (features.row_cv >= thresholds.gamma && slice_size > 8) {
        score = model_saturating_add(score, (size_t)(padding_ratio * 200000.0));
    }
    if (features.avg_row <= 2.0 && slice_size >= 32) {
        score = model_saturating_add(score, 50000);
    }
    score = model_saturating_add(score, model_saturating_mul(features.nrows / std::max<size_t>(1, slice_size), 32));
    score = model_saturating_add(score, model_saturating_mul(rank_candidate_pair_bits_order_score(pair_bits), 200));
    score = model_saturating_add(score, model_saturating_mul(ppw > 0 ? 32 / ppw : 32, 20));
    decision.score = score;
    return decision;
}

rank_candidate_prune_decision_t rank_candidate_score_algorithm(
    const rank_candidate_matrix_features_t& features,
    const std::string& algorithm
) {
    bool simple_fixed = false;
    index_t simple_elements = 0;
    if (parse_simple_csr_algorithm(algorithm.c_str(), simple_fixed, simple_elements)) {
        if (simple_fixed) return rank_candidate_score_fixed(features, 0, (word_t)simple_elements);
        return rank_candidate_score_row(features, 0, 1);
    }

    word_t pair_bits = 0;
    word_t delta_bits = 0;
    word_t value_bits = 0;
    word_t slice_size = 32;
    bool permuted = false;
    if (parse_rank_reg_algorithm(algorithm.c_str(), pair_bits, delta_bits, value_bits)) {
        rank_candidate_prune_decision_t decision = rank_candidate_score_row(features, pair_bits, 1);
        decision.score = model_saturating_add(decision.score, 50);
        return decision;
    }

    if (parse_rank_sell_algorithm(algorithm.c_str(), pair_bits, slice_size, delta_bits, value_bits)) {
        return rank_candidate_score_sell(features, pair_bits, slice_size);
    }

    if (parse_rank_algorithm(algorithm.c_str(), pair_bits, delta_bits, value_bits, permuted)) {
        return rank_candidate_score_row(features, pair_bits, 1);
    }

    word_t rows_per_thread = 1;
    if (parse_rank_multirow_algorithm(algorithm.c_str(), pair_bits, rows_per_thread, delta_bits, value_bits)) {
        return rank_candidate_score_row(features, pair_bits, rows_per_thread);
    }

    if (parse_rank_warp_row_algorithm(algorithm.c_str(), pair_bits, delta_bits, value_bits)) {
        return rank_candidate_score_warp_row(features, pair_bits);
    }

    if (parse_rank_block_row_algorithm(algorithm.c_str(), pair_bits, delta_bits, value_bits)) {
        return rank_candidate_score_block_row(features, pair_bits);
    }

    word_t chunk_words = 1;
    if (parse_rank_fixed_algorithm(algorithm.c_str(), pair_bits, chunk_words, delta_bits, value_bits)) {
        return rank_candidate_score_fixed(features, pair_bits, chunk_words);
    }

    rank_candidate_prune_decision_t decision;
    decision.score = 500000 + rank_candidate_pair_bits_order_score(8);
    return decision;
}

std::vector<std::string> prune_and_sort_rank_candidates(
    const std::string& label,
    const std::vector<std::string>& candidates,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const size_t nnz
) {
    if (candidates.empty()) return candidates;

    const rank_candidate_matrix_features_t features = analyze_rank_candidate_matrix(header, row_lengths, nnz);
    const bool pruning_enabled = !env_flag_explicitly_disabled("CSR_DTANS_PRUNE");
    const bool verbose = env_flag_enabled("CSR_DTANS_PRUNE_VERBOSE");

    struct scored_candidate_t {
        std::string algorithm;
        rank_candidate_prune_decision_t decision;
        size_t original_index = 0;
    };

    std::vector<scored_candidate_t> kept;
    kept.reserve(candidates.size());
    size_t pruned_count = 0;

    for (size_t i = 0; i < candidates.size(); i++) {
        scored_candidate_t scored;
        scored.algorithm = candidates[i];
        scored.decision = rank_candidate_score_algorithm(features, scored.algorithm);
        scored.original_index = i;

        if (pruning_enabled && !scored.decision.keep) {
            pruned_count++;
            if (verbose) {
                std::cerr << label << " prune " << scored.algorithm
                          << " reason=" << scored.decision.reason
                          << " score=" << scored.decision.score
                          << std::endl;
            }
            continue;
        }
        kept.push_back(std::move(scored));
    }

    if (kept.empty()) {
        std::cerr << label << " pruning would remove all candidates; falling back to original order." << std::endl;
        return candidates;
    }

    const rank_candidate_policy_thresholds_t thresholds = rank_candidate_policy_thresholds();
    const rank_candidate_policy_t policy = rank_candidate_policy_for_matrix(features, thresholds);

    std::stable_sort(
        kept.begin(),
        kept.end(),
        [](const scored_candidate_t& a, const scored_candidate_t& b) {
            if (a.decision.score != b.decision.score) return a.decision.score < b.decision.score;
            return a.original_index < b.original_index;
        }
    );

    std::vector<std::string> ordered;
    ordered.reserve(kept.size());
    for (const scored_candidate_t& scored : kept) {
        ordered.push_back(scored.algorithm);
    }

    std::cerr << label << " matrix analysis:"
              << " nrows=" << features.nrows
              << " nnz=" << features.nnz
              << " avg_row=" << features.avg_row
              << " min_row=" << features.min_row
              << " max_row=" << features.max_row
              << " rows<=4=" << features.rows_le_4
              << " short4_ratio=" << features.short4_ratio
              << " max/avg=" << features.max_to_avg
              << " row_cv=" << features.row_cv
              << " policy=" << rank_candidate_policy_name(policy)
              << " alpha=(" << thresholds.alpha1 << "," << thresholds.alpha2 << "," << thresholds.alpha3 << ")"
              << " beta=" << thresholds.beta
              << " gamma=" << thresholds.gamma
              << " candidates_in=" << candidates.size()
              << " kept=" << ordered.size()
              << " pruned=" << pruned_count
              << " pruning=" << (pruning_enabled ? "on" : "off")
              << std::endl;

    if (verbose) {
        std::cerr << label << " candidate order:";
        const size_t preview = std::min<size_t>(ordered.size(), 24);
        for (size_t i = 0; i < preview; i++) std::cerr << " " << ordered[i];
        if (ordered.size() > preview) std::cerr << " ...";
        std::cerr << std::endl;
    }

    return ordered;
}

constexpr size_t RANK_NN_FEATURE_DIM = 48;

struct rank_nn_model_t {
    size_t input_dim = 0;
    size_t hidden_dim = 0;
    std::vector<double> mean;
    std::vector<double> scale;
    std::vector<double> w1;
    std::vector<double> b1;
    std::vector<double> w2;
    double b2 = 0.0;
    bool loaded = false;
};

bool rank_nn_read_vector(std::istream& in, const size_t count, std::vector<double>& values) {
    values.resize(count);
    for (size_t i = 0; i < count; i++) {
        if (!(in >> values[i])) return false;
    }
    return true;
}

bool load_rank_nn_model(const fs::path& path, rank_nn_model_t& model) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "Failed to open RANK NN model: " << path << std::endl;
        return false;
    }

    model = rank_nn_model_t();
    std::string token;
    while (in >> token) {
        if (token.empty()) continue;
        if (token[0] == '#') {
            std::string ignored;
            std::getline(in, ignored);
            continue;
        }
        if (token == "input_dim" || token == "features") {
            in >> model.input_dim;
        } else if (token == "hidden_dim" || token == "hidden") {
            in >> model.hidden_dim;
        } else if (token == "mean") {
            if (model.input_dim == 0 || !rank_nn_read_vector(in, model.input_dim, model.mean)) return false;
        } else if (token == "scale") {
            if (model.input_dim == 0 || !rank_nn_read_vector(in, model.input_dim, model.scale)) return false;
        } else if (token == "w1") {
            if (model.input_dim == 0 || model.hidden_dim == 0
                || !rank_nn_read_vector(in, model.input_dim * model.hidden_dim, model.w1)) return false;
        } else if (token == "b1") {
            if (model.hidden_dim == 0 || !rank_nn_read_vector(in, model.hidden_dim, model.b1)) return false;
        } else if (token == "w2") {
            if (model.hidden_dim == 0 || !rank_nn_read_vector(in, model.hidden_dim, model.w2)) return false;
        } else if (token == "b2") {
            in >> model.b2;
        } else {
            std::cerr << "Unknown token in RANK NN model " << path << ": " << token << std::endl;
            return false;
        }
    }

    if (model.input_dim == 0 || model.hidden_dim == 0
        || model.w1.size() != model.input_dim * model.hidden_dim
        || model.b1.size() != model.hidden_dim
        || model.w2.size() != model.hidden_dim) {
        std::cerr << "Invalid RANK NN model dimensions in " << path << std::endl;
        return false;
    }
    if (model.mean.empty()) model.mean.assign(model.input_dim, 0.0);
    if (model.scale.empty()) model.scale.assign(model.input_dim, 1.0);
    if (model.mean.size() != model.input_dim || model.scale.size() != model.input_dim) {
        std::cerr << "Invalid RANK NN normalization dimensions in " << path << std::endl;
        return false;
    }
    for (double& value : model.scale) {
        if (value == 0.0 || !std::isfinite(value)) value = 1.0;
    }
    model.loaded = true;
    return true;
}

double rank_nn_predict(const rank_nn_model_t& model, const std::vector<double>& raw_features) {
    std::vector<double> x(model.input_dim, 0.0);
    const size_t feature_count = std::min(model.input_dim, raw_features.size());
    for (size_t i = 0; i < feature_count; i++) {
        x[i] = (raw_features[i] - model.mean[i]) / model.scale[i];
    }

    double score = model.b2;
    for (size_t hidden = 0; hidden < model.hidden_dim; hidden++) {
        double z = model.b1[hidden];
        for (size_t feature = 0; feature < model.input_dim; feature++) {
            z += model.w1[hidden * model.input_dim + feature] * x[feature];
        }
        score += model.w2[hidden] * std::tanh(z);
    }
    return score;
}

void rank_nn_set_feature(std::vector<double>& features, const size_t index, const double value) {
    if (index < features.size()) features[index] = std::isfinite(value) ? value : 0.0;
}

std::vector<double> rank_nn_candidate_features(
    const rank_candidate_matrix_features_t& matrix_features,
    const std::string& algorithm
) {
    std::vector<double> features(RANK_NN_FEATURE_DIM, 0.0);
    const double nrows = std::max<double>(1.0, (double)matrix_features.nrows);
    rank_nn_set_feature(features, 0, 1.0);
    rank_nn_set_feature(features, 1, std::log1p((double)matrix_features.nrows) / 20.0);
    rank_nn_set_feature(features, 2, std::log1p((double)matrix_features.nnz) / 25.0);
    rank_nn_set_feature(features, 3, std::log1p(matrix_features.avg_row) / 10.0);
    rank_nn_set_feature(features, 4, std::log1p((double)matrix_features.max_row) / 12.0);
    rank_nn_set_feature(features, 5, std::log1p((double)matrix_features.min_row) / 8.0);
    rank_nn_set_feature(features, 6, matrix_features.short4_ratio);
    rank_nn_set_feature(features, 7, (double)matrix_features.rows_le_1 / nrows);
    rank_nn_set_feature(features, 8, (double)matrix_features.rows_le_2 / nrows);
    rank_nn_set_feature(features, 9, (double)matrix_features.rows_le_8 / nrows);
    rank_nn_set_feature(features, 10, (double)matrix_features.rows_le_16 / nrows);
    rank_nn_set_feature(features, 11, (double)matrix_features.rows_le_32 / nrows);
    rank_nn_set_feature(features, 12, std::log1p(matrix_features.max_to_avg) / 8.0);
    rank_nn_set_feature(features, 13, std::log1p(matrix_features.row_cv) / 4.0);
    rank_nn_set_feature(features, 14, (double)matrix_features.empty_rows / nrows);

    const rank_candidate_policy_thresholds_t thresholds = rank_candidate_policy_thresholds();
    const rank_candidate_policy_t policy = rank_candidate_policy_for_matrix(matrix_features, thresholds);
    rank_nn_set_feature(features, 15 + (size_t)policy, 1.0);

    word_t pair_bits = 0;
    word_t delta_bits = RANK_AUTO_BITS;
    word_t value_bits = RANK_AUTO_BITS;
    word_t rows_per_thread = 1;
    word_t chunk_words = 0;
    word_t group_threads = 1;
    word_t rows_per_group = 1;
    word_t rows_per_warp = 1;
    word_t slice_size = 32;
    bool permuted = false;
    bool simple_fixed = false;
    index_t simple_elements = 0;

    enum class nn_family_t {
        simple_row,
        simple_fixed,
        rank_row,
        multi,
        fixed,
        warp,
        block,
        unused0,
        unused1,
        unused2,
        row_delta,
        other
    };
    nn_family_t family = nn_family_t::other;

    if (parse_simple_csr_algorithm(algorithm.c_str(), simple_fixed, simple_elements)) {
        family = simple_fixed ? nn_family_t::simple_fixed : nn_family_t::simple_row;
        chunk_words = simple_fixed ? (word_t)simple_elements : 0;
    } else if (parse_rank_reg_algorithm(algorithm.c_str(), pair_bits, delta_bits, value_bits)) {
        family = nn_family_t::rank_row;
    } else if (parse_rank_sell_algorithm(algorithm.c_str(), pair_bits, slice_size, delta_bits, value_bits)) {
        family = nn_family_t::warp;
        rows_per_warp = slice_size;
    } else if (parse_rank_multirow_algorithm(algorithm.c_str(), pair_bits, rows_per_thread, delta_bits, value_bits)) {
        family = rows_per_thread <= 1 ? nn_family_t::rank_row : nn_family_t::multi;
    } else if (parse_rank_warp_row_algorithm(algorithm.c_str(), pair_bits, delta_bits, value_bits)) {
        family = nn_family_t::warp;
    } else if (parse_rank_block_row_algorithm(algorithm.c_str(), pair_bits, delta_bits, value_bits)) {
        family = nn_family_t::block;
    } else if (parse_rank_fixed_algorithm(algorithm.c_str(), pair_bits, chunk_words, delta_bits, value_bits)) {
        family = nn_family_t::fixed;
    } else if (parse_rank_row_delta_algorithm(algorithm.c_str(), pair_bits, rows_per_warp, delta_bits, value_bits)) {
        family = nn_family_t::row_delta;
    } else if (parse_rank_algorithm(algorithm.c_str(), pair_bits, delta_bits, value_bits, permuted)) {
        family = nn_family_t::rank_row;
    }

    const size_t family_index = (size_t)family;
    if (family_index <= (size_t)nn_family_t::row_delta) {
        rank_nn_set_feature(features, 23 + family_index, 1.0);
    }

    const size_t ppw = rank_candidate_pairs_per_word(pair_bits);
    const bool auto_bits = delta_bits == RANK_AUTO_BITS || value_bits == RANK_AUTO_BITS;
    const size_t elements_per_thread = family == nn_family_t::fixed
        ? (pair_bits == 0 ? (size_t)chunk_words : (size_t)chunk_words * ppw)
        : (family == nn_family_t::simple_fixed ? (size_t)simple_elements : 0);
    double parallel_round_ratio = 0.0;
    if (family == nn_family_t::warp) {
        parallel_round_ratio = matrix_features.avg_row / std::max(1.0, (double)WARP_SIZE * (double)ppw);
    } else if (family == nn_family_t::block) {
        parallel_round_ratio = matrix_features.avg_row / std::max(1.0, 256.0 * (double)ppw);
    }

    const rank_candidate_prune_decision_t structural = rank_candidate_score_algorithm(matrix_features, algorithm);
    rank_nn_set_feature(features, 20, (double)pair_bits / 32.0);
    rank_nn_set_feature(features, 21, (double)ppw / 32.0);
    rank_nn_set_feature(features, 22, auto_bits ? 1.0 : 0.0);
    rank_nn_set_feature(features, 34, (double)rows_per_thread / 8.0);
    rank_nn_set_feature(features, 35, std::log1p((double)chunk_words) / 8.0);
    rank_nn_set_feature(features, 36, std::log1p((double)group_threads) / std::log(1025.0));
    rank_nn_set_feature(features, 37, (double)rows_per_group / 64.0);
    rank_nn_set_feature(features, 38, (double)rows_per_warp / 32.0);
    rank_nn_set_feature(features, 39, auto_bits ? -1.0 : (double)delta_bits / 32.0);
    rank_nn_set_feature(features, 40, auto_bits ? -1.0 : (double)value_bits / 32.0);
    rank_nn_set_feature(features, 41, rows_per_warp > 1 ? std::log2((double)rows_per_warp) / 5.0 : 0.0);
    rank_nn_set_feature(features, 42, std::log1p((double)structural.score) / 20.0);
    rank_nn_set_feature(features, 43, std::log1p((double)elements_per_thread) / 10.0);
    rank_nn_set_feature(features, 44, parallel_round_ratio);
    rank_nn_set_feature(features, 45, policy == rank_candidate_policy_t::fixed_chunk ? 1.0 : 0.0);
    rank_nn_set_feature(features, 46, (double)sizeof(value_t) / 8.0);
    rank_nn_set_feature(features, 47, structural.keep ? 1.0 : 0.0);
    return features;
}

struct rank_nn_scored_candidate_t {
    std::string algorithm;
    double nn_score = 0.0;
    size_t structural_score = 0;
    size_t original_index = 0;
};

std::vector<std::string> rank_nn_order_and_select_candidates(
    const std::string& label,
    const std::vector<std::string>& candidates,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const size_t nnz
) {
    std::vector<std::string> prefiltered = candidates;
    if (!env_flag_explicitly_disabled("CSR_DTANS_RANK_NN_PREFILTER")) {
        prefiltered = prune_and_sort_rank_candidates(label + " prefilter", candidates, header, row_lengths, nnz);
    }

    rank_nn_model_t model;
    const char* const model_path = std::getenv("CSR_DTANS_RANK_NN_MODEL");
    const bool has_model = model_path && model_path[0] != '\0' && load_rank_nn_model(model_path, model);
    if (!has_model) {
        std::cerr << label << " RANK NN model not loaded; using structural score fallback."
                  << " Set CSR_DTANS_RANK_NN_MODEL=/path/model.txt to enable MLP inference." << std::endl;
    }

    const rank_candidate_matrix_features_t matrix_features = analyze_rank_candidate_matrix(header, row_lengths, nnz);
    std::vector<rank_nn_scored_candidate_t> scored;
    scored.reserve(prefiltered.size());
    for (size_t i = 0; i < prefiltered.size(); i++) {
        const rank_candidate_prune_decision_t structural = rank_candidate_score_algorithm(matrix_features, prefiltered[i]);
        rank_nn_scored_candidate_t candidate;
        candidate.algorithm = prefiltered[i];
        candidate.structural_score = structural.score;
        candidate.original_index = i;
        candidate.nn_score = has_model
            ? rank_nn_predict(model, rank_nn_candidate_features(matrix_features, prefiltered[i]))
            : std::log1p((double)structural.score);
        scored.push_back(std::move(candidate));
    }

    std::stable_sort(
        scored.begin(),
        scored.end(),
        [](const rank_nn_scored_candidate_t& a, const rank_nn_scored_candidate_t& b) {
            if (a.nn_score != b.nn_score) return a.nn_score < b.nn_score;
            if (a.structural_score != b.structural_score) return a.structural_score < b.structural_score;
            return a.original_index < b.original_index;
        }
    );

    size_t top_k = scored.size();
    if (!env_flag_enabled("CSR_DTANS_RANK_NN_MEASURE_ALL")) {
        top_k = env_size_t(
            "CSR_DTANS_RANK_NN_TOPK",
            has_model ? 32 : 64,
            1,
            std::max<size_t>(1, scored.size())
        );
        top_k = std::min(top_k, scored.size());
    }

    std::vector<std::string> ordered;
    ordered.reserve(top_k + 8);
    std::set<std::string> inserted;
    const auto add_candidate = [&](const std::string& algorithm) {
        if (inserted.insert(algorithm).second) ordered.push_back(algorithm);
    };
    for (size_t i = 0; i < top_k; i++) add_candidate(scored[i].algorithm);

    if (!env_flag_explicitly_disabled("CSR_DTANS_RANK_NN_GUARD")) {
        const std::string guard_candidates[] = {
            "CSR-dtANS_RANK8",
            "CSR-dtANS_RANK_REG8",
            "CSR-dtANS_RANK_SELL8_S32",
            "CSR-dtANS_RANK16",
            "CSR-dtANS_RANK_FIXED8_W1",
            "CSR-dtANS_RANK_WARP8",
            "CSR-dtANS_RANK_BLOCK32"
        };
        for (const std::string& guard : guard_candidates) {
            if (std::find(prefiltered.begin(), prefiltered.end(), guard) != prefiltered.end()) add_candidate(guard);
        }
    }

    std::cerr << label << " NN ordering:"
              << " candidates_in=" << candidates.size()
              << " prefiltered=" << prefiltered.size()
              << " selected=" << ordered.size()
              << " model=" << (has_model ? model_path : "fallback")
              << " top_k=" << top_k
              << std::endl;
    if (env_flag_enabled("CSR_DTANS_RANK_NN_VERBOSE")) {
        const size_t preview = std::min<size_t>(scored.size(), 32);
        for (size_t i = 0; i < preview; i++) {
            std::cerr << label << " NN candidate " << i
                      << " algorithm=" << scored[i].algorithm
                      << " nn_score=" << scored[i].nn_score
                      << " structural_score=" << scored[i].structural_score
                      << std::endl;
        }
    }
    return ordered;
}

struct simple_csr_row_model_stats_t {
    size_t stream_128b_ops = 0;
    size_t x_read_128b_ops = 0;
    size_t pair_slot_ops = 0;
    size_t active_pair_ops = 0;
    size_t model_score = 0;
};

simple_csr_row_model_stats_t estimate_simple_csr_row_model(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind
) {
    const size_t nnz = coo_col_ind.size();
    const size_t row_ptr_read_bytes = 2 * (size_t)header.nrows * sizeof(index_t);
    const size_t matrix_read_bytes = nnz * (sizeof(index_t) + sizeof(value_t));
    simple_csr_row_model_stats_t model;
    model.stream_128b_ops = ceil_div_size_t(row_ptr_read_bytes + matrix_read_bytes, 128);
    model.active_pair_ops = nnz;

    const size_t warp_count = ceil_div_size_t((size_t)header.nrows, WARP_SIZE);
    std::array<size_t, WARP_SIZE> x_lines {};
    for (size_t warp = 0; warp < warp_count; warp++) {
        size_t max_length = 0;
        for (word_t lane = 0; lane < WARP_SIZE; lane++) {
            const size_t row = warp * WARP_SIZE + lane;
            if (row < (size_t)header.nrows) {
                max_length = std::max(max_length, (size_t)row_lengths[row]);
            }
        }
        model.pair_slot_ops += max_length;

        for (size_t element = 0; element < max_length; element++) {
            size_t line_count = 0;
            for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                const size_t row = warp * WARP_SIZE + lane;
                if (row >= (size_t)header.nrows || element >= (size_t)row_lengths[row]) continue;
                const index_t col = coo_col_ind[csr_row_ptr[row] + element];
                const size_t line = ((size_t)col * sizeof(value_t)) / 128;
                bool seen = false;
                for (size_t i = 0; i < line_count; i++) {
                    if (x_lines[i] == line) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) x_lines[line_count++] = line;
            }
            model.x_read_128b_ops += line_count;
        }
    }

    model.model_score = 0;
    model.model_score = model_saturating_add(model.model_score, model_saturating_mul(model.stream_128b_ops, model_weight("CSR_DTANS_MODEL_STREAM_128B_W", 1000)));
    model.model_score = model_saturating_add(model.model_score, model_saturating_mul(model.x_read_128b_ops, model_weight("CSR_DTANS_MODEL_X_128B_W", 1300)));
    model.model_score = model_saturating_add(model.model_score, model_saturating_mul(model.pair_slot_ops, model_weight("CSR_DTANS_MODEL_CSR_PAIR_SLOT_W", 6)));
    model.model_score = model_saturating_add(model.model_score, model_saturating_mul(model.active_pair_ops, model_weight("CSR_DTANS_MODEL_CSR_ACTIVE_PAIR_W", 4)));
    return model;
}

size_t ceil_log2_size_t(size_t value) {
    size_t log = 0;
    value = value > 1 ? value - 1 : 0;
    while (value > 0) {
        value >>= 1;
        log++;
    }
    return log;
}

simple_csr_row_model_stats_t estimate_simple_csr_fixed_model(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& coo_col_ind,
    const index_t elements_per_thread
) {
    simple_csr_row_model_stats_t model;
    const size_t nnz = coo_col_ind.size();
    if (elements_per_thread == 0) return model;

    const size_t chunk_count = ceil_div_size_t(nnz, elements_per_thread);
    const size_t row_search_steps = ceil_log2_size_t((size_t)header.nrows + 1);
    const size_t matrix_read_bytes = nnz * (sizeof(index_t) + sizeof(value_t));
    const size_t row_search_bytes = chunk_count * row_search_steps * sizeof(index_t);
    model.stream_128b_ops = ceil_div_size_t(matrix_read_bytes + row_search_bytes, 128);
    model.pair_slot_ops = chunk_count * elements_per_thread;
    model.active_pair_ops = nnz;

    const size_t warp_count = ceil_div_size_t(chunk_count, WARP_SIZE);
    std::array<size_t, WARP_SIZE> x_lines {};
    for (size_t warp = 0; warp < warp_count; warp++) {
        for (index_t element = 0; element < elements_per_thread; element++) {
            size_t line_count = 0;
            for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                const size_t chunk = warp * WARP_SIZE + lane;
                const size_t nnz_index = chunk * elements_per_thread + element;
                if (nnz_index >= nnz) continue;
                const size_t line = ((size_t)coo_col_ind[nnz_index] * sizeof(value_t)) / 128;
                bool seen = false;
                for (size_t i = 0; i < line_count; i++) {
                    if (x_lines[i] == line) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) x_lines[line_count++] = line;
            }
            model.x_read_128b_ops += line_count;
        }
    }

    model.model_score = 0;
    model.model_score = model_saturating_add(model.model_score, model_saturating_mul(model.stream_128b_ops, model_weight("CSR_DTANS_MODEL_STREAM_128B_W", 1000)));
    model.model_score = model_saturating_add(model.model_score, model_saturating_mul(model.x_read_128b_ops, model_weight("CSR_DTANS_MODEL_X_128B_W", 1300)));
    model.model_score = model_saturating_add(model.model_score, model_saturating_mul(model.pair_slot_ops, model_weight("CSR_DTANS_MODEL_FIXED_PAIR_SLOT_W", 10)));
    model.model_score = model_saturating_add(model.model_score, model_saturating_mul(model.active_pair_ops, model_weight("CSR_DTANS_MODEL_FIXED_ACTIVE_PAIR_W", 6)));
    model.model_score = model_saturating_add(model.model_score, model_saturating_mul(chunk_count * row_search_steps, model_weight("CSR_DTANS_MODEL_FIXED_ROW_SEARCH_W", 10)));
    model.model_score = model_saturating_add(model.model_score, model_saturating_mul(chunk_count, model_weight("CSR_DTANS_MODEL_FIXED_ATOMIC_W", 30)));
    return model;
}

struct measured_rank_best_candidate_t {
    std::string algorithm;
    std::string selected_config;
    bool success = false;
    size_t size = (size_t)-1;
    double kernel_time_seconds = -1.0;
    double cold_start_seconds = -1.0;
    double compression_time_seconds = -1.0;
    rank8_compression_stats_t stats;
};

bool measured_rank_best_candidate_is_better(
    const measured_rank_best_candidate_t& candidate,
    const bool has_best,
    const measured_rank_best_candidate_t& best
) {
    if (!candidate.success || candidate.kernel_time_seconds <= 0 || candidate.size == (size_t)-1) return false;
    if (!has_best) return true;
    if (candidate.kernel_time_seconds != best.kernel_time_seconds) {
        return candidate.kernel_time_seconds < best.kernel_time_seconds;
    }
    return candidate.size < best.size;
}

int benchmark_rank_best_measured(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, rank8_compression_stats_t& rank_stats, std::vector<index_t> permutation = std::vector<index_t>()) {
    bool has_best = false;
    measured_rank_best_candidate_t best;
    const word_t candidate_pair_bits[] = {0, 1, 2, 4, 8, 16, 32};
    const auto tuning_start = steady_clock_t::now();

    const auto consider_candidate = [&](const measured_rank_best_candidate_t& candidate) {
        if (!candidate.success || candidate.kernel_time_seconds <= 0 || candidate.size == (size_t)-1) {
            std::cerr << "rank best measured candidate " << candidate.algorithm
                      << " failed or produced invalid timing." << std::endl;
            return;
        }

        std::cerr << "rank best measured candidate " << candidate.algorithm
                  << " selected_config=" << candidate.selected_config
                  << " kernel_s=" << candidate.kernel_time_seconds
                  << " compress_s=" << candidate.compression_time_seconds
                  << " size_bytes=" << candidate.size
                  << " base_128B_ops=" << candidate.stats.packed_warp_ops
                  << " escape_128B_ops=" << candidate.stats.escape_warp_ops
                  << " total_128B_est=" << candidate.stats.selection_score
                  << std::endl;

        if (measured_rank_best_candidate_is_better(candidate, has_best, best)) {
            has_best = true;
            best = candidate;
        }
    };

#if !CSR_DTANS_CORE_ALGORITHMS_ONLY
    {
        measured_rank_best_candidate_t candidate;
        candidate.algorithm = "CSR_SIMPLE_ROW";
        candidate.selected_config = "CSR_SIMPLE_ROW";
        std::vector<value_t> candidate_res = res;
        benchmark_runtime_clear_cold_start_seconds();
        candidate.success = benchmark_simple_csr(
            alpha,
            beta,
            header,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            candidate_res,
            candidate.size,
            runs,
            candidate.kernel_time_seconds,
            candidate.compression_time_seconds,
            false,
            0
        ) == RETURN_SUCCESS;
        candidate.cold_start_seconds = benchmark_runtime_cold_start_seconds();

        if (candidate.success) {
            const simple_csr_row_model_stats_t model = estimate_simple_csr_row_model(header, row_lengths, csr_row_ptr, coo_col_ind);
            candidate.stats.selected_config = candidate.selected_config;
            candidate.stats.pair_bits = 0;
            candidate.stats.delta_bits = 0;
            candidate.stats.value_bits = 0;
            candidate.stats.escape_bytes = 0;
            candidate.stats.delta_escape_bytes = 0;
            candidate.stats.value_escape_bytes = 0;
            candidate.stats.theoretical_base_words = ceil_div_size_t(
                2 * (size_t)header.nrows * sizeof(index_t)
                    + coo_val.size() * (sizeof(index_t) + sizeof(value_t)),
                sizeof(word_t)
            );
            candidate.stats.base_words = candidate.stats.theoretical_base_words;
            candidate.stats.packed_warp_ops = model.stream_128b_ops;
            candidate.stats.escape_warp_ops = 0;
            candidate.stats.pair_slot_ops = model.pair_slot_ops;
            candidate.stats.active_pair_ops = model.active_pair_ops;
            candidate.stats.x_read_128b_ops = model.x_read_128b_ops;
            candidate.stats.selection_score = model.stream_128b_ops;
            candidate.stats.model_score = model.model_score;
        } else {
            reset_cuda_after_failed_algorithm(candidate.algorithm);
        }

        consider_candidate(candidate);
    }
#endif

    std::vector<std::string> rank_candidates;
    for (const word_t candidate_pair_bit : candidate_pair_bits) {
        rank_candidates.push_back("CSR-dtANS_RANK" + std::to_string(candidate_pair_bit));
        rank_candidates.push_back("CSR-dtANS_RANK_REG" + std::to_string(candidate_pair_bit));
        for (word_t rows_per_thread = 2; rows_per_thread <= 8; rows_per_thread++) {
            rank_candidates.push_back(
                "CSR-dtANS_RANK_MULTI" + std::to_string(candidate_pair_bit)
                    + "_R" + std::to_string(rows_per_thread)
            );
        }
    }
    rank_candidates = prune_and_sort_rank_candidates(
        "rank best measured",
        rank_candidates,
        header,
        row_lengths,
        coo_col_ind.size()
    );

    for (const std::string& algorithm : rank_candidates) {
        word_t candidate_pair_bit = 0;
        word_t rows_per_thread = 1;
        word_t parsed_delta_bits = RANK_AUTO_BITS;
        word_t parsed_value_bits = RANK_AUTO_BITS;
        bool permuted = false;
        if (!parse_rank_multirow_algorithm(algorithm.c_str(), candidate_pair_bit, rows_per_thread, parsed_delta_bits, parsed_value_bits)
            && !parse_rank_algorithm(algorithm.c_str(), candidate_pair_bit, parsed_delta_bits, parsed_value_bits, permuted)) {
            continue;
        }

        measured_rank_best_candidate_t candidate;
        candidate.algorithm = algorithm;
        std::vector<value_t> candidate_res = res;
        benchmark_runtime_clear_cold_start_seconds();
        candidate.success = benchmark_rank8(
            alpha,
            beta,
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            vec,
            candidate_res,
            candidate.size,
            runs,
            candidate.kernel_time_seconds,
            candidate.compression_time_seconds,
            candidate.stats,
            candidate_pair_bit,
            parsed_delta_bits,
            parsed_value_bits,
            permutation,
            rows_per_thread
        ) == RETURN_SUCCESS;
        candidate.cold_start_seconds = benchmark_runtime_cold_start_seconds();

        if (candidate.success) {
            candidate.selected_config = candidate.stats.selected_config;
            if (candidate.selected_config.empty()) {
                candidate.selected_config = candidate.algorithm + "_M"
                    + std::to_string(candidate.stats.delta_bits)
                    + "_N" + std::to_string(candidate.stats.value_bits);
            }
        } else {
            reset_cuda_after_failed_algorithm(candidate.algorithm);
        }

        consider_candidate(candidate);
    }

    if (!has_best) {
        std::cerr << "rank best measured failed: no candidate completed successfully." << std::endl;
        return RETURN_ERROR;
    }

    size = best.size;
    kernel_time_seconds = best.kernel_time_seconds;
    benchmark_runtime_set_cold_start_seconds(best.cold_start_seconds);
    compression_time_seconds = elapsed_seconds(tuning_start);
    rank_stats = best.stats;
    rank_stats.selected_config = best.selected_config;
    std::cerr << "rank best measured selected " << best.selected_config
              << " kernel_s=" << kernel_time_seconds
              << " selected_compress_s=" << best.compression_time_seconds
              << " total_tune_s=" << compression_time_seconds
              << " size_bytes=" << size
              << std::endl;
    return RETURN_SUCCESS;
}

int benchmark_rank_best(value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<value_t>& vec, std::vector<value_t>& res, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, rank8_compression_stats_t& rank_stats, std::vector<index_t> permutation = std::vector<index_t>()) {
    (void)alpha;
    (void)beta;
    CudaContext context;

    std::vector<value_t> permuted_res;
    if (permutation.empty()) {
        permuted_res = std::move(res);
    } else {
        assert(permutation.size() == res.size());
        permuted_res.resize(res.size());
        for (size_t i = 0; i < res.size(); i++) {
            permuted_res[i] = res[permutation[i]];
        }
    }

    bool has_best = false;
    size_t best_size = (size_t)-1;
    index_t best_blocks = 0;
    word_t best_pair_bits = 0;
    word_t best_delta_bits = 0;
    word_t best_value_bits = 0;
    rank8_compression_stats_t best_stats;
    bool best_is_simple_csr_row = false;
    std::vector<index_t> best_simple_csr_row_ptr;
    std::vector<word_t> best_stream;
    std::vector<size_t> best_offsets;
    std::vector<index_t> best_delta_decode_table;
    std::vector<value_t> best_value_decode_table;

    const word_t candidate_pair_bits[] = {0, 1, 2, 4, 8, 16, 32};
    const auto compression_start = steady_clock_t::now();
    {
        size_t candidate_size = (size_t)-1;
        std::vector<index_t> candidate_csr_row_ptr;
        CHECK_CALL(prepare_simple_csr_matrix(
            header,
            csr_row_ptr,
            coo_col_ind,
            coo_val,
            candidate_size,
            candidate_csr_row_ptr
        ));

        rank8_compression_stats_t candidate_stats;
        const simple_csr_row_model_stats_t model = estimate_simple_csr_row_model(header, row_lengths, csr_row_ptr, coo_col_ind);
        candidate_stats.pair_bits = 0;
        candidate_stats.delta_bits = 0;
        candidate_stats.value_bits = 0;
        candidate_stats.escape_bytes = 0;
        candidate_stats.delta_escape_bytes = 0;
        candidate_stats.value_escape_bytes = 0;
        candidate_stats.theoretical_base_words = ceil_div_size_t(
            2 * (size_t)header.nrows * sizeof(index_t)
                + coo_val.size() * (sizeof(index_t) + sizeof(value_t)),
            sizeof(word_t)
        );
        candidate_stats.base_words = candidate_stats.theoretical_base_words;
        candidate_stats.header_warp_ops = 0;
        candidate_stats.packed_warp_ops = model.stream_128b_ops;
        candidate_stats.escape_warp_ops = 0;
        candidate_stats.delta_escape_warp_ops = 0;
        candidate_stats.value_escape_warp_ops = 0;
        candidate_stats.pair_slot_ops = model.pair_slot_ops;
        candidate_stats.active_pair_ops = model.active_pair_ops;
        candidate_stats.x_read_128b_ops = model.x_read_128b_ops;
        candidate_stats.selection_score = model.stream_128b_ops;
        candidate_stats.model_score = model.model_score;

        std::cerr << "rank auto candidate CSR_SIMPLE_ROW"
                  << " base_128B_ops=" << candidate_stats.packed_warp_ops
                  << " escape_128B_ops=" << candidate_stats.escape_warp_ops
                  << " x_read_128B_ops=" << candidate_stats.x_read_128b_ops
                  << " pair_slot_ops=" << candidate_stats.pair_slot_ops
                  << " active_pair_ops=" << candidate_stats.active_pair_ops
                  << " total_128B_est=" << candidate_stats.selection_score
                  << " model_score=" << candidate_stats.model_score
                  << " size_bytes=" << candidate_size
                  << std::endl;

        if (rank8_candidate_is_better(candidate_stats, candidate_size, has_best, best_stats, best_size)) {
            has_best = true;
            best_size = candidate_size;
            best_stats = candidate_stats;
            best_is_simple_csr_row = true;
            best_simple_csr_row_ptr = std::move(candidate_csr_row_ptr);
        }
    }

    for (const word_t candidate_pair_bit : candidate_pair_bits) {
        std::vector<word_t> candidate_stream;
        std::vector<size_t> candidate_offsets;
        std::vector<index_t> candidate_delta_decode_table;
        std::vector<value_t> candidate_value_decode_table;
        index_t candidate_blocks = 0;
        word_t candidate_delta_bits = RANK_AUTO_BITS;
        word_t candidate_value_bits = RANK_AUTO_BITS;
        size_t candidate_size = (size_t)-1;
        rank8_compression_stats_t candidate_stats;

        CHECK_CALL(prepare_rank8_matrix(header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, candidate_size, candidate_stream, candidate_offsets, candidate_delta_decode_table, candidate_value_decode_table, candidate_blocks, candidate_pair_bit, candidate_delta_bits, candidate_value_bits, permutation, &candidate_stats.escape_bytes, &candidate_stats.delta_escape_bytes, &candidate_stats.value_escape_bytes, &candidate_stats));

        std::cerr << "rank auto candidate rank" << candidate_pair_bit
                  << " m=" << candidate_delta_bits
                  << " n=" << candidate_value_bits
                  << " base_128B_ops=" << candidate_stats.packed_warp_ops
                  << " actual_base_words=" << candidate_stats.base_words
                  << " escape_128B_ops=" << candidate_stats.escape_warp_ops
                  << " x_read_128B_ops=" << candidate_stats.x_read_128b_ops
                  << " pair_slot_ops=" << candidate_stats.pair_slot_ops
                  << " active_pair_ops=" << candidate_stats.active_pair_ops
                  << " total_128B_est=" << candidate_stats.selection_score
                  << " model_score=" << candidate_stats.model_score
                  << " size_bytes=" << candidate_size
                  << std::endl;

        if (rank8_candidate_is_better(candidate_stats, candidate_size, has_best, best_stats, best_size)) {
            has_best = true;
            best_size = candidate_size;
            best_blocks = candidate_blocks;
            best_pair_bits = candidate_pair_bit;
            best_delta_bits = candidate_delta_bits;
            best_value_bits = candidate_value_bits;
            best_stats = candidate_stats;
            best_is_simple_csr_row = false;
            best_simple_csr_row_ptr.clear();
            best_stream = std::move(candidate_stream);
            best_offsets = std::move(candidate_offsets);
            best_delta_decode_table = std::move(candidate_delta_decode_table);
            best_value_decode_table = std::move(candidate_value_decode_table);
        }
    }

    if (!has_best) return RETURN_ERROR;
    size = best_size;
    rank_stats = best_stats;
    compression_time_seconds = elapsed_seconds(compression_start);
    if (best_is_simple_csr_row) {
        rank_stats.selected_config = "CSR_SIMPLE_ROW";
        std::cerr << "rank auto selected CSR_SIMPLE_ROW"
                  << " base_128B_ops=" << best_stats.packed_warp_ops
                  << " escape_128B_ops=" << best_stats.escape_warp_ops
                  << " x_read_128B_ops=" << best_stats.x_read_128b_ops
                  << " pair_slot_ops=" << best_stats.pair_slot_ops
                  << " active_pair_ops=" << best_stats.active_pair_ops
                  << " total_128B_est=" << best_stats.selection_score
                  << " model_score=" << best_stats.model_score
                  << " size_bytes=" << best_size
                  << std::endl;

        simple_csr_spmat_t simple_csr_mat;
        CHECK_CALL(create_simple_csr_matrix(simple_csr_mat, best_simple_csr_row_ptr, coo_col_ind, coo_val));

        const std::vector<value_t>& simple_csr_res = permutation.empty() ? permuted_res : res;
        value_t *d_vec, *d_res, *d_scratch_res;
        CHECK_CALL(copy_vector_to_device(d_vec, vec));
        CHECK_CALL(copy_vector_to_device(d_res, simple_csr_res));
        CHECK_CALL(copy_vector_to_device(d_scratch_res, simple_csr_res));

        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CALL(simple_csr_row_spmat_vec_mul_kernel_benchmark(simple_csr_mat, d_vec, d_res, d_scratch_res, runs, kernel_time_seconds));
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CALL(destroy_simple_csr_matrix(simple_csr_mat));
        CHECK_CUDA(cudaFree(d_vec));
        CHECK_CUDA(cudaFree(d_res));
        CHECK_CUDA(cudaFree(d_scratch_res));

        return RETURN_SUCCESS;
    }

    rank_stats.selected_config = "CSR-dtANS_RANK" + std::to_string(best_pair_bits)
        + "_M" + std::to_string(best_delta_bits)
        + "_N" + std::to_string(best_value_bits);
    std::cerr << "rank auto selected rank" << best_pair_bits
              << " m=" << best_delta_bits
              << " n=" << best_value_bits
              << " base_128B_ops=" << best_stats.packed_warp_ops
              << " actual_base_words=" << best_stats.base_words
              << " escape_128B_ops=" << best_stats.escape_warp_ops
              << " x_read_128B_ops=" << best_stats.x_read_128b_ops
              << " pair_slot_ops=" << best_stats.pair_slot_ops
              << " active_pair_ops=" << best_stats.active_pair_ops
              << " total_128B_est=" << best_stats.selection_score
              << " model_score=" << best_stats.model_score
              << " size_bytes=" << best_size
              << std::endl;

    rank8_spmat_t rank8_mat;
    CHECK_CALL(create_rank8_matrix(rank8_mat, best_stream, best_offsets, best_delta_decode_table, best_value_decode_table, best_pair_bits, best_delta_bits, best_value_bits, best_blocks, header.nrows, 1));

    value_t *d_vec, *d_permuted_res, *d_scratch_permuted_res;
    CHECK_CALL(copy_vector_to_device(d_vec, vec));
    CHECK_CALL(copy_vector_to_device(d_permuted_res, permuted_res));
    CHECK_CALL(copy_vector_to_device(d_scratch_permuted_res, permuted_res));

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CALL(rank8_spmat_vec_mul_kernel_benchmark(rank8_mat, d_vec, d_permuted_res, d_scratch_permuted_res, runs, kernel_time_seconds));
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CALL(destroy_rank8_matrix(rank8_mat));
    CHECK_CUDA(cudaFree(d_vec));
    CHECK_CUDA(cudaFree(d_permuted_res));
    CHECK_CUDA(cudaFree(d_scratch_permuted_res));

    return 0;
}

int benchmark(const char* algorithm, value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& coo_row_ind, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<value_t>& vec, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, rank8_compression_stats_t& rank_stats, std::vector<index_t> permutation);

struct adaptive_rank_candidate_t {
    std::string algorithm;
    std::string family;
    std::string selected_config;
    bool success = false;
    double kernel_time_seconds = -1.0;
    double cold_start_seconds = -1.0;
    double compression_time_seconds = -1.0;
    size_t size = (size_t)-1;
    rank8_compression_stats_t stats;
};

bool adaptive_candidate_is_better(
    const adaptive_rank_candidate_t& candidate,
    const adaptive_rank_candidate_t& best
) {
    if (!candidate.success || candidate.kernel_time_seconds < 0) return false;
    if (!best.success || best.kernel_time_seconds < 0) return true;
    if (candidate.kernel_time_seconds != best.kernel_time_seconds) {
        return candidate.kernel_time_seconds < best.kernel_time_seconds;
    }
    if (candidate.stats.model_score != best.stats.model_score) {
        return candidate.stats.model_score < best.stats.model_score;
    }
    if (candidate.size != best.size) return candidate.size < best.size;
    return candidate.algorithm < best.algorithm;
}

std::string selected_config_for_adaptive_candidate(
    const std::string& algorithm,
    const rank8_compression_stats_t& stats
) {
    if (!stats.selected_config.empty()) return stats.selected_config;

    bool simple_fixed = false;
    index_t simple_elements = 0;
    word_t simple_block_threads = 0;
    if (parse_simple_csr_algorithm(algorithm.c_str(), simple_fixed, simple_elements, simple_block_threads)) {
        return algorithm;
    }

    word_t pair_bits = 0;
    word_t delta_bits = 0;
    word_t value_bits = 0;
    word_t block_threads = 0;
    bool permuted = false;
    if (parse_rank_reg_algorithm(algorithm.c_str(), pair_bits, delta_bits, value_bits, block_threads)) {
        return "CSR-dtANS_RANK_REG" + std::to_string(stats.pair_bits)
            + "_M" + std::to_string(stats.delta_bits)
            + "_N" + std::to_string(stats.value_bits)
            + "_B" + std::to_string(rank_reg_default_block_threads(block_threads));
    }

    if (parse_rank_algorithm(algorithm.c_str(), pair_bits, delta_bits, value_bits, permuted, block_threads)) {
        std::string selected = "CSR-dtANS_RANK" + std::to_string(stats.pair_bits)
            + "_M" + std::to_string(stats.delta_bits)
            + "_N" + std::to_string(stats.value_bits);
        if (block_threads != 0) selected += "_B" + std::to_string(block_threads);
        return selected;
    }

    word_t rows_per_thread = 1;
    if (parse_rank_multirow_algorithm(algorithm.c_str(), pair_bits, rows_per_thread, delta_bits, value_bits, block_threads)) {
        std::string selected = "CSR-dtANS_RANK_MULTI" + std::to_string(stats.pair_bits)
            + "_R" + std::to_string(rows_per_thread)
            + "_M" + std::to_string(stats.delta_bits)
            + "_N" + std::to_string(stats.value_bits);
        if (block_threads != 0) selected += "_B" + std::to_string(block_threads);
        return selected;
    }

    if (parse_rank_warp_row_algorithm(algorithm.c_str(), pair_bits, delta_bits, value_bits, block_threads)) {
        std::string selected = "CSR-dtANS_RANK_WARP" + std::to_string(stats.pair_bits)
            + "_M" + std::to_string(stats.delta_bits)
            + "_N" + std::to_string(stats.value_bits);
        if (block_threads != 0) selected += "_B" + std::to_string(block_threads);
        return selected;
    }

    if (parse_rank_block_row_algorithm(algorithm.c_str(), pair_bits, delta_bits, value_bits)) {
        return "CSR-dtANS_RANK_BLOCK" + std::to_string(stats.pair_bits)
            + "_M" + std::to_string(stats.delta_bits)
            + "_N" + std::to_string(stats.value_bits);
    }

    word_t chunk_words = 0;
    if (parse_rank_fixed_algorithm(algorithm.c_str(), pair_bits, chunk_words, delta_bits, value_bits, block_threads)) {
        std::string selected = "CSR-dtANS_RANK_FIXED" + std::to_string(stats.pair_bits)
            + "_W" + std::to_string(chunk_words)
            + "_M" + std::to_string(stats.delta_bits)
            + "_N" + std::to_string(stats.value_bits);
        if (block_threads != 0) selected += "_B" + std::to_string(block_threads);
        return selected;
    }

    return algorithm;
}

void fill_simple_candidate_stats(
    const std::string& algorithm,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    rank8_compression_stats_t& stats
) {
    bool fixed_nnz = false;
    index_t elements_per_thread = 0;
    if (!parse_simple_csr_algorithm(algorithm.c_str(), fixed_nnz, elements_per_thread)) return;

    const simple_csr_row_model_stats_t model = fixed_nnz
        ? estimate_simple_csr_fixed_model(header, coo_col_ind, elements_per_thread)
        : estimate_simple_csr_row_model(header, row_lengths, csr_row_ptr, coo_col_ind);
    stats.selected_config = algorithm;
    stats.pair_bits = 0;
    stats.delta_bits = 0;
    stats.value_bits = 0;
    stats.escape_bytes = 0;
    stats.delta_escape_bytes = 0;
    stats.value_escape_bytes = 0;
    stats.theoretical_base_words = ceil_div_size_t(model.stream_128b_ops * 128, sizeof(word_t));
    stats.base_words = stats.theoretical_base_words;
    stats.header_warp_ops = 0;
    stats.packed_warp_ops = model.stream_128b_ops;
    stats.escape_warp_ops = 0;
    stats.delta_escape_warp_ops = 0;
    stats.value_escape_warp_ops = 0;
    stats.pair_slot_ops = model.pair_slot_ops;
    stats.active_pair_ops = model.active_pair_ops;
    stats.x_read_128b_ops = model.x_read_128b_ops;
    stats.selection_score = model.stream_128b_ops;
    stats.model_score = model.model_score;
}

const char* rank_best_search_family_name(const rank_best_search_family_t family) {
    switch (family) {
        case rank_best_search_family_t::simple_row: return "simple_row";
        case rank_best_search_family_t::simple: return "simple";
        case rank_best_search_family_t::simple_fixed: return "simple_fixed";
        case rank_best_search_family_t::rank: return "rank";
        case rank_best_search_family_t::reg: return "reg";
        case rank_best_search_family_t::fixed: return "fixed";
        case rank_best_search_family_t::multi: return "multi";
        case rank_best_search_family_t::row_delta: return "row_delta";
    }
    return "unknown";
}

void append_simple_best_candidates(std::vector<std::string>& candidates, const bool include_row, const size_t max_simple_fixed_elements) {
    if (include_row) candidates.push_back("CSR_SIMPLE_ROW");
    for (size_t elements = 1; elements <= max_simple_fixed_elements; elements <<= 1) {
        candidates.push_back("CSR_SIMPLE_FIXED" + std::to_string(elements));
    }
}

void append_rank_best_candidates(std::vector<std::string>& candidates) {
    const std::vector<word_t> pair_bits_list = {8, 16, 4, 32, 2, 1, 0};
    for (const word_t pair_bits : pair_bits_list) {
        candidates.push_back("CSR-dtANS_RANK" + std::to_string(pair_bits));
        candidates.push_back("CSR-dtANS_RANK_REG" + std::to_string(pair_bits));
        for (word_t rows_per_thread = 2; rows_per_thread <= 8; rows_per_thread++) {
            candidates.push_back(
                "CSR-dtANS_RANK_MULTI" + std::to_string(pair_bits)
                    + "_R" + std::to_string(rows_per_thread)
            );
        }
    }
}

void append_reg_rank_best_candidates(std::vector<std::string>& candidates) {
    const std::vector<word_t> pair_bits_list = {8, 16, 4, 32, 2, 1, 0};
    for (const word_t pair_bits : pair_bits_list) {
        candidates.push_back("CSR-dtANS_RANK_REG" + std::to_string(pair_bits));
    }
}

void append_sell_rank_best_candidates(std::vector<std::string>& candidates) {
    const std::vector<word_t> pair_bits_list = {8, 16, 4, 32, 2, 1, 0};
    const std::vector<word_t> slice_sizes = {32, 16, 8};
    for (const word_t pair_bits : pair_bits_list) {
        for (const word_t slice_size : slice_sizes) {
            candidates.push_back(
                "CSR-dtANS_RANK_SELL" + std::to_string(pair_bits)
                    + "_S" + std::to_string(slice_size)
            );
        }
    }
}

void append_multirow_rank_best_candidates(std::vector<std::string>& candidates) {
    const std::vector<word_t> pair_bits_list = {8, 16, 4, 32, 2, 1, 0};
    for (const word_t pair_bits : pair_bits_list) {
        for (word_t rows_per_thread = 1; rows_per_thread <= 8; rows_per_thread++) {
            candidates.push_back(
                "CSR-dtANS_RANK_MULTI" + std::to_string(pair_bits)
                    + "_R" + std::to_string(rows_per_thread)
            );
        }
    }
}

void append_fixed_rank_best_candidates(
    std::vector<std::string>& candidates,
    const size_t max_fixed_w,
    const size_t max_fixed0_elements
) {
    const std::vector<word_t> pair_bits_list = {8, 16, 4, 32, 2, 1};
    for (const word_t pair_bits : pair_bits_list) {
        for (word_t chunk_words = 1; chunk_words <= max_fixed_w; chunk_words++) {
            candidates.push_back(
                "CSR-dtANS_RANK_FIXED" + std::to_string(pair_bits)
                    + "_W" + std::to_string(chunk_words)
            );
        }
    }
    for (word_t elements_per_thread = 1; elements_per_thread <= max_fixed0_elements; elements_per_thread <<= 1) {
        candidates.push_back(
            "CSR-dtANS_RANK_FIXED0_W" + std::to_string(elements_per_thread)
        );
    }
}

void append_row_group_rank_best_candidates(std::vector<std::string>& candidates) {
    const std::vector<word_t> pair_bits_list = {8, 16, 4, 32, 2, 1, 0};
    for (const word_t pair_bits : pair_bits_list) {
        candidates.push_back("CSR-dtANS_RANK_WARP" + std::to_string(pair_bits));
        candidates.push_back("CSR-dtANS_RANK_BLOCK" + std::to_string(pair_bits));
    }
}

void append_row_delta_rank_best_candidates(std::vector<std::string>& candidates) {
    const std::vector<word_t> pair_bits_list = {8, 16, 4, 32, 2, 1, 0};
    for (const word_t pair_bits : pair_bits_list) {
        for (word_t rows_per_warp = 1, row_bits = 0; rows_per_warp <= WARP_SIZE; rows_per_warp <<= 1, row_bits++) {
            if (row_bits > pair_bits) continue;
            const word_t payload_bits = pair_bits - row_bits;
            for (word_t delta_bits = 0; delta_bits <= payload_bits; delta_bits++) {
                candidates.push_back(
                    "CSR-dtANS_RANK_ROWDELTA" + std::to_string(pair_bits)
                        + "_C" + std::to_string(rows_per_warp)
                        + "_M" + std::to_string(delta_bits)
                );
            }
        }
    }
}

std::vector<std::string> make_rank_best_candidates_for_family(
    const rank_best_search_family_t family,
    const bool exhaustive
) {
    const size_t max_simple_fixed_elements = env_size_t(
        "CSR_DTANS_BEST_ALL_MAX_SIMPLE_FIXED",
        exhaustive ? 128 : 32,
        1,
        4096
    );
    const size_t max_fixed_w = env_size_t(
        "CSR_DTANS_BEST_ALL_MAX_FIXED_W",
        8,
        1,
        1024
    );
    const size_t max_fixed0_elements = env_size_t(
        "CSR_DTANS_BEST_ALL_MAX_FIXED0_ELEMENTS",
        128,
        1,
        4096
    );
    std::vector<std::string> candidates;
    candidates.reserve(4096);
    switch (family) {
        case rank_best_search_family_t::simple_row:
#if CSR_DTANS_CORE_ALGORITHMS_ONLY
            break;
#else
            candidates.push_back("CSR_SIMPLE_ROW");
            break;
#endif
        case rank_best_search_family_t::simple:
#if CSR_DTANS_CORE_ALGORITHMS_ONLY
            break;
#else
            append_simple_best_candidates(candidates, true, max_simple_fixed_elements);
            break;
#endif
        case rank_best_search_family_t::simple_fixed:
#if CSR_DTANS_CORE_ALGORITHMS_ONLY
            break;
#else
            append_simple_best_candidates(candidates, false, max_simple_fixed_elements);
            break;
#endif
        case rank_best_search_family_t::rank:
            append_rank_best_candidates(candidates);
            append_sell_rank_best_candidates(candidates);
            break;
        case rank_best_search_family_t::reg:
            append_reg_rank_best_candidates(candidates);
            break;
        case rank_best_search_family_t::multi:
            append_multirow_rank_best_candidates(candidates);
            break;
        case rank_best_search_family_t::fixed:
            append_fixed_rank_best_candidates(candidates, max_fixed_w, max_fixed0_elements);
            break;
        case rank_best_search_family_t::row_delta:
#if CSR_DTANS_CORE_ALGORITHMS_ONLY
            break;
#else
            append_row_delta_rank_best_candidates(candidates);
            break;
#endif
    }
    return candidates;
}

std::vector<std::string> make_rank_best_all_candidates(const bool exhaustive) {
    const size_t max_simple_fixed_elements = env_size_t(
        "CSR_DTANS_BEST_ALL_MAX_SIMPLE_FIXED",
        exhaustive ? 128 : 32,
        1,
        4096
    );
    const size_t max_fixed_w = env_size_t(
        "CSR_DTANS_BEST_ALL_MAX_FIXED_W",
        8,
        1,
        1024
    );
    const size_t max_fixed0_elements = env_size_t(
        "CSR_DTANS_BEST_ALL_MAX_FIXED0_ELEMENTS",
        128,
        1,
        4096
    );
    std::vector<std::string> candidates;
    candidates.reserve(4096);
#if CSR_DTANS_CORE_ALGORITHMS_ONLY
    append_rank_best_candidates(candidates);
    append_sell_rank_best_candidates(candidates);
    append_fixed_rank_best_candidates(candidates, max_fixed_w, max_fixed0_elements);
    append_row_group_rank_best_candidates(candidates);
#else
    append_simple_best_candidates(candidates, true, max_simple_fixed_elements);
    append_rank_best_candidates(candidates);
    append_sell_rank_best_candidates(candidates);
    append_fixed_rank_best_candidates(candidates, max_fixed_w, max_fixed0_elements);
    append_row_group_rank_best_candidates(candidates);
    append_row_delta_rank_best_candidates(candidates);
#endif
    return candidates;
}

int benchmark_rank_candidate_list_measured(
    const std::string& label,
    const std::vector<std::string>& candidates,
    value_t alpha,
    value_t beta,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& coo_row_ind,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<value_t>& vec,
    size_t& size,
    const size_t runs,
    double& kernel_time_seconds,
    double& compression_time_seconds,
    rank8_compression_stats_t& rank_stats,
    const std::vector<index_t>& permutation,
    const bool candidates_are_preordered = false
) {
    const auto tuning_start = steady_clock_t::now();
    const std::vector<std::string> ordered_candidates = candidates_are_preordered
        ? candidates
        : prune_and_sort_rank_candidates(
            label,
            candidates,
            header,
            row_lengths,
            coo_col_ind.size()
        );
    std::cerr << label << " generated " << candidates.size()
              << " measured candidates, running " << ordered_candidates.size()
              << (candidates_are_preordered ? " preordered candidates" : "")
              << std::endl;

    adaptive_rank_candidate_t best;
    size_t completed_candidates = 0;
    size_t failed_candidates = 0;

    for (const std::string& algorithm : ordered_candidates) {
        adaptive_rank_candidate_t candidate;
        candidate.algorithm = algorithm;
        candidate.family = label;
        set_benchmark_search_cutoffs(false, 0.0, best.success, best.kernel_time_seconds, runs);
        benchmark_runtime_clear_cold_start_seconds();
        candidate.success = benchmark(
            algorithm.c_str(),
            alpha,
            beta,
            header,
            coo_row_ind,
            coo_col_ind,
            coo_val,
            row_lengths,
            csr_row_ptr,
            vec,
            candidate.size,
            runs,
            candidate.kernel_time_seconds,
            candidate.compression_time_seconds,
            candidate.stats,
            permutation
        ) == RETURN_SUCCESS;
        candidate.cold_start_seconds = benchmark_runtime_cold_start_seconds();
        restore_benchmark_outer_cutoff(false, 0.0);

        if (candidate.success) {
            completed_candidates++;
            fill_simple_candidate_stats(algorithm, header, row_lengths, csr_row_ptr, coo_col_ind, candidate.stats);
            candidate.selected_config = selected_config_for_adaptive_candidate(algorithm, candidate.stats);
            candidate.stats.selected_config = candidate.selected_config;
        } else {
            failed_candidates++;
            reset_cuda_after_failed_algorithm(algorithm);
        }

        std::cerr << label << " candidate " << algorithm
                  << " selected_config=" << (candidate.selected_config.empty() ? "N/A" : candidate.selected_config)
                  << " status=" << (candidate.success ? "SUCCESS" : "FAILURE")
                  << " kernel_s=" << candidate.kernel_time_seconds
                  << " compress_s=" << candidate.compression_time_seconds
                  << " size_bytes=" << candidate.size
                  << " base_128B_ops=" << candidate.stats.packed_warp_ops
                  << " escape_128B_ops=" << candidate.stats.escape_warp_ops
                  << " total_128B_est=" << candidate.stats.selection_score
                  << std::endl;

        if (adaptive_candidate_is_better(candidate, best)) best = candidate;
    }

    if (!best.success) {
        std::cerr << label << " failed: no candidate completed successfully."
                  << " completed=" << completed_candidates
                  << " failed=" << failed_candidates
                  << std::endl;
        return RETURN_ERROR;
    }

    size = best.size;
    kernel_time_seconds = best.kernel_time_seconds;
    benchmark_runtime_set_cold_start_seconds(best.cold_start_seconds);
    compression_time_seconds = elapsed_seconds(tuning_start);
    rank_stats = best.stats;
    rank_stats.selected_config = best.selected_config;

    std::cerr << label << " selected " << best.selected_config
              << " kernel_s=" << kernel_time_seconds
              << " selected_candidate_compress_s=" << best.compression_time_seconds
              << " total_tune_s=" << compression_time_seconds
              << " size_bytes=" << size
              << " completed=" << completed_candidates
              << " failed=" << failed_candidates
              << std::endl;

    return RETURN_SUCCESS;
}

int benchmark_rank_parallel_adaptive(
    value_t alpha,
    value_t beta,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& coo_row_ind,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<value_t>& vec,
    size_t& size,
    const size_t runs,
    double& kernel_time_seconds,
    double& compression_time_seconds,
    rank8_compression_stats_t& rank_stats,
    const std::vector<index_t>& permutation
) {
    const auto adaptive_start = steady_clock_t::now();
    adaptive_rank_candidate_t best_row;
    adaptive_rank_candidate_t best_fixed;

    const std::vector<std::string> row_candidates = {
#if !CSR_DTANS_CORE_ALGORITHMS_ONLY
        "CSR_SIMPLE_ROW",
#endif
        "CSR-dtANS_RANK0",
        "CSR-dtANS_RANK1",
        "CSR-dtANS_RANK2",
        "CSR-dtANS_RANK4",
        "CSR-dtANS_RANK8",
        "CSR-dtANS_RANK16",
        "CSR-dtANS_RANK32"
    };
    const std::vector<index_t> simple_fixed_elements = {1, 2, 4, 8, 16, 32};
    const std::vector<word_t> multi_pair_bits = {0, 1, 2, 4, 8, 16, 32};
    const std::vector<word_t> fixed_pair_bits = {1, 2, 4, 8, 16, 32};
    const std::vector<word_t> fixed_chunk_words = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<word_t> fixed0_elements = {1, 2, 4, 8, 16, 32, 64, 128};
#if CSR_DTANS_CORE_ALGORITHMS_ONLY
    (void)simple_fixed_elements;
#endif

    const auto run_candidate = [&](const std::string& algorithm, const std::string& family) {
        adaptive_rank_candidate_t candidate;
        candidate.algorithm = algorithm;
        candidate.family = family;
        benchmark_runtime_clear_cold_start_seconds();
        candidate.success = benchmark(
            algorithm.c_str(),
            alpha,
            beta,
            header,
            coo_row_ind,
            coo_col_ind,
            coo_val,
            row_lengths,
            csr_row_ptr,
            vec,
            candidate.size,
            runs,
            candidate.kernel_time_seconds,
            candidate.compression_time_seconds,
            candidate.stats,
            permutation
        ) == RETURN_SUCCESS;
        candidate.cold_start_seconds = benchmark_runtime_cold_start_seconds();

        if (candidate.success) {
            fill_simple_candidate_stats(algorithm, header, row_lengths, csr_row_ptr, coo_col_ind, candidate.stats);
            candidate.selected_config = selected_config_for_adaptive_candidate(algorithm, candidate.stats);
            candidate.stats.selected_config = candidate.selected_config;
        }

        std::cerr << "adaptive candidate family=" << family
                  << " algorithm=" << algorithm
                  << " selected_config=" << (candidate.selected_config.empty() ? "N/A" : candidate.selected_config)
                  << " status=" << (candidate.success ? "SUCCESS" : "FAILURE")
                  << " kernel_s=" << candidate.kernel_time_seconds
                  << " size_bytes=" << candidate.size
                  << " model_score=" << candidate.stats.model_score
                  << std::endl;

        if (family == "row") {
            if (adaptive_candidate_is_better(candidate, best_row)) best_row = candidate;
        } else {
            if (adaptive_candidate_is_better(candidate, best_fixed)) best_fixed = candidate;
        }
    };

    std::vector<std::string> adaptive_row_candidates = row_candidates;
    for (const word_t pair_bits : multi_pair_bits) {
        for (word_t rows_per_thread = 2; rows_per_thread <= 8; rows_per_thread++) {
            adaptive_row_candidates.push_back(
                "CSR-dtANS_RANK_MULTI" + std::to_string(pair_bits)
                    + "_R" + std::to_string(rows_per_thread)
            );
        }
    }
    adaptive_row_candidates = prune_and_sort_rank_candidates(
        "adaptive row",
        adaptive_row_candidates,
        header,
        row_lengths,
        coo_col_ind.size()
    );
    for (const std::string& candidate : adaptive_row_candidates) {
        run_candidate(candidate, "row");
    }

    std::vector<std::string> adaptive_fixed_candidates;
#if !CSR_DTANS_CORE_ALGORITHMS_ONLY
    for (const index_t elements : simple_fixed_elements) {
        adaptive_fixed_candidates.push_back("CSR_SIMPLE_FIXED" + std::to_string(elements));
    }
#endif
    for (const word_t pair_bits : fixed_pair_bits) {
        for (const word_t chunk_words : fixed_chunk_words) {
            adaptive_fixed_candidates.push_back(
                "CSR-dtANS_RANK_FIXED" + std::to_string(pair_bits) + "_W" + std::to_string(chunk_words)
            );
        }
    }
    for (const word_t elements : fixed0_elements) {
        adaptive_fixed_candidates.push_back("CSR-dtANS_RANK_FIXED0_W" + std::to_string(elements));
    }
    adaptive_fixed_candidates = prune_and_sort_rank_candidates(
        "adaptive fixed",
        adaptive_fixed_candidates,
        header,
        row_lengths,
        coo_col_ind.size()
    );
    for (const std::string& candidate : adaptive_fixed_candidates) {
        run_candidate(candidate, "fixed");
    }

    if (!best_row.success && !best_fixed.success) return RETURN_ERROR;
    const adaptive_rank_candidate_t& best = adaptive_candidate_is_better(best_fixed, best_row)
        ? best_fixed
        : best_row;

    size = best.size;
    kernel_time_seconds = best.kernel_time_seconds;
    benchmark_runtime_set_cold_start_seconds(best.cold_start_seconds);
    compression_time_seconds = elapsed_seconds(adaptive_start);
    rank_stats = best.stats;
    rank_stats.selected_config = best.selected_config;

    std::cerr << "adaptive row best selected_config="
              << (best_row.selected_config.empty() ? "N/A" : best_row.selected_config)
              << " kernel_s=" << best_row.kernel_time_seconds
              << " size_bytes=" << best_row.size << std::endl;
    std::cerr << "adaptive fixed best selected_config="
              << (best_fixed.selected_config.empty() ? "N/A" : best_fixed.selected_config)
              << " kernel_s=" << best_fixed.kernel_time_seconds
              << " size_bytes=" << best_fixed.size << std::endl;
    std::cerr << "adaptive selected family=" << best.family
              << " selected_config=" << best.selected_config
              << " kernel_s=" << kernel_time_seconds
              << " size_bytes=" << size
              << " tuning_s=" << compression_time_seconds
              << std::endl;

    return RETURN_SUCCESS;
}

int benchmark_rank_family_best_measured(
    value_t alpha,
    value_t beta,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& coo_row_ind,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<value_t>& vec,
    size_t& size,
    const size_t runs,
    double& kernel_time_seconds,
    double& compression_time_seconds,
    rank8_compression_stats_t& rank_stats,
    const std::vector<index_t>& permutation,
    const rank_best_search_family_t family,
    const bool exhaustive
) {
    const std::vector<std::string> candidates = make_rank_best_candidates_for_family(family, exhaustive);
    const std::string label = std::string("rank best ") + rank_best_search_family_name(family);
    return benchmark_rank_candidate_list_measured(
        label,
        candidates,
        alpha,
        beta,
        header,
        coo_row_ind,
        coo_col_ind,
        coo_val,
        row_lengths,
        csr_row_ptr,
        vec,
        size,
        runs,
        kernel_time_seconds,
        compression_time_seconds,
        rank_stats,
        permutation
    );
}

int benchmark_rank_nn_best_measured(
    value_t alpha,
    value_t beta,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& coo_row_ind,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<value_t>& vec,
    size_t& size,
    const size_t runs,
    double& kernel_time_seconds,
    double& compression_time_seconds,
    rank8_compression_stats_t& rank_stats,
    const std::vector<index_t>& permutation,
    const bool exhaustive
) {
    const std::vector<std::string> candidates = make_rank_best_all_candidates(exhaustive);
    const std::vector<std::string> ordered_candidates = rank_nn_order_and_select_candidates(
        "rank nn best",
        candidates,
        header,
        row_lengths,
        coo_col_ind.size()
    );
    return benchmark_rank_candidate_list_measured(
        "rank nn best",
        ordered_candidates,
        alpha,
        beta,
        header,
        coo_row_ind,
        coo_col_ind,
        coo_val,
        row_lengths,
        csr_row_ptr,
        vec,
        size,
        runs,
        kernel_time_seconds,
        compression_time_seconds,
        rank_stats,
        permutation,
        true
    );
}

int benchmark_rank_best_all_measured(
    value_t alpha,
    value_t beta,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& coo_row_ind,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<value_t>& vec,
    size_t& size,
    const size_t runs,
    double& kernel_time_seconds,
    double& compression_time_seconds,
    rank8_compression_stats_t& rank_stats,
    const std::vector<index_t>& permutation,
    const bool exhaustive
) {
    const auto tuning_start = steady_clock_t::now();
    const std::vector<word_t> all_pair_bits = {8, 16, 4, 32, 2, 1, 0};
    const std::vector<word_t> fixed_pair_bits = {8, 16, 4, 32, 2, 1};

    const size_t max_simple_fixed_elements = env_size_t(
        "CSR_DTANS_BEST_ALL_MAX_SIMPLE_FIXED",
        exhaustive ? 128 : 32,
        1,
        4096
    );
    const size_t max_fixed_w = env_size_t(
        "CSR_DTANS_BEST_ALL_MAX_FIXED_W",
        8,
        1,
        1024
    );
    const size_t max_fixed0_elements = env_size_t(
        "CSR_DTANS_BEST_ALL_MAX_FIXED0_ELEMENTS",
        128,
        1,
        4096
    );
#if CSR_DTANS_CORE_ALGORITHMS_ONLY
    (void)max_simple_fixed_elements;
#endif

    std::vector<std::string> candidates;
    candidates.reserve(4096);

#if !CSR_DTANS_CORE_ALGORITHMS_ONLY
    candidates.push_back("CSR_SIMPLE_ROW");
    for (size_t elements = 1; elements <= max_simple_fixed_elements; elements <<= 1) {
        candidates.push_back("CSR_SIMPLE_FIXED" + std::to_string(elements));
    }
#endif

    for (const word_t pair_bits : all_pair_bits) {
        candidates.push_back("CSR-dtANS_RANK" + std::to_string(pair_bits));
        candidates.push_back("CSR-dtANS_RANK_REG" + std::to_string(pair_bits));
    }

    for (const word_t pair_bits : all_pair_bits) {
        for (word_t rows_per_thread = 2; rows_per_thread <= 8; rows_per_thread++) {
            candidates.push_back(
                "CSR-dtANS_RANK_MULTI" + std::to_string(pair_bits)
                    + "_R" + std::to_string(rows_per_thread)
            );
        }
    }

    for (const word_t pair_bits : all_pair_bits) {
        candidates.push_back("CSR-dtANS_RANK_WARP" + std::to_string(pair_bits));
        candidates.push_back("CSR-dtANS_RANK_BLOCK" + std::to_string(pair_bits));
    }

    for (const word_t pair_bits : fixed_pair_bits) {
        for (word_t chunk_words = 1; chunk_words <= max_fixed_w; chunk_words++) {
            candidates.push_back(
                "CSR-dtANS_RANK_FIXED" + std::to_string(pair_bits)
                    + "_W" + std::to_string(chunk_words)
            );
        }
    }
    for (word_t elements_per_thread = 1; elements_per_thread <= max_fixed0_elements; elements_per_thread <<= 1) {
        candidates.push_back(
            "CSR-dtANS_RANK_FIXED0_W" + std::to_string(elements_per_thread)
        );
    }

#if !CSR_DTANS_CORE_ALGORITHMS_ONLY
    for (const word_t pair_bits : all_pair_bits) {
        for (word_t rows_per_warp = 1, row_bits = 0; rows_per_warp <= WARP_SIZE; rows_per_warp <<= 1, row_bits++) {
            if (row_bits > pair_bits) continue;
            const word_t payload_bits = pair_bits - row_bits;
            for (word_t delta_bits = 0; delta_bits <= payload_bits; delta_bits++) {
                candidates.push_back(
                    "CSR-dtANS_RANK_ROWDELTA" + std::to_string(pair_bits)
                        + "_C" + std::to_string(rows_per_warp)
                        + "_M" + std::to_string(delta_bits)
                );
            }
        }
    }
#endif

    const std::vector<std::string> ordered_candidates = prune_and_sort_rank_candidates(
        "rank best all",
        candidates,
        header,
        row_lengths,
        coo_col_ind.size()
    );
    std::cerr << "rank best all generated " << candidates.size()
              << " measured candidates, running " << ordered_candidates.size()
              << " max_simple_fixed=" << max_simple_fixed_elements
              << " max_fixed_w=" << max_fixed_w
              << " max_fixed0_elements=" << max_fixed0_elements
              << std::endl;

    adaptive_rank_candidate_t best;
    size_t completed_candidates = 0;
    size_t failed_candidates = 0;

    for (const std::string& algorithm : ordered_candidates) {
        adaptive_rank_candidate_t candidate;
        candidate.algorithm = algorithm;
        candidate.family = "all";
        set_benchmark_search_cutoffs(false, 0.0, best.success, best.kernel_time_seconds, runs);
        benchmark_runtime_clear_cold_start_seconds();
        candidate.success = benchmark(
            algorithm.c_str(),
            alpha,
            beta,
            header,
            coo_row_ind,
            coo_col_ind,
            coo_val,
            row_lengths,
            csr_row_ptr,
            vec,
            candidate.size,
            runs,
            candidate.kernel_time_seconds,
            candidate.compression_time_seconds,
            candidate.stats,
            permutation
        ) == RETURN_SUCCESS;
        candidate.cold_start_seconds = benchmark_runtime_cold_start_seconds();
        restore_benchmark_outer_cutoff(false, 0.0);

        if (candidate.success) {
            completed_candidates++;
            fill_simple_candidate_stats(algorithm, header, row_lengths, csr_row_ptr, coo_col_ind, candidate.stats);
            candidate.selected_config = selected_config_for_adaptive_candidate(algorithm, candidate.stats);
            candidate.stats.selected_config = candidate.selected_config;
        } else {
            failed_candidates++;
            reset_cuda_after_failed_algorithm(algorithm);
        }

        std::cerr << "rank best all candidate " << algorithm
                  << " selected_config=" << (candidate.selected_config.empty() ? "N/A" : candidate.selected_config)
                  << " status=" << (candidate.success ? "SUCCESS" : "FAILURE")
                  << " kernel_s=" << candidate.kernel_time_seconds
                  << " compress_s=" << candidate.compression_time_seconds
                  << " size_bytes=" << candidate.size
                  << " base_128B_ops=" << candidate.stats.packed_warp_ops
                  << " escape_128B_ops=" << candidate.stats.escape_warp_ops
                  << " total_128B_est=" << candidate.stats.selection_score
                  << std::endl;

        if (adaptive_candidate_is_better(candidate, best)) best = candidate;
    }

    if (!best.success) {
        std::cerr << "rank best all failed: no candidate completed successfully."
                  << " completed=" << completed_candidates
                  << " failed=" << failed_candidates
                  << std::endl;
        return RETURN_ERROR;
    }

    size = best.size;
    kernel_time_seconds = best.kernel_time_seconds;
    benchmark_runtime_set_cold_start_seconds(best.cold_start_seconds);
    compression_time_seconds = elapsed_seconds(tuning_start);
    rank_stats = best.stats;
    rank_stats.selected_config = best.selected_config;

    std::cerr << "rank best all selected " << best.selected_config
              << " kernel_s=" << kernel_time_seconds
              << " selected_candidate_compress_s=" << best.compression_time_seconds
              << " total_tune_s=" << compression_time_seconds
              << " size_bytes=" << size
              << " completed=" << completed_candidates
              << " failed=" << failed_candidates
              << std::endl;

    return RETURN_SUCCESS;
}

int benchmark(const char* algorithm, value_t alpha, value_t beta, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& coo_row_ind, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<value_t>& vec, size_t& size, const size_t runs, double& kernel_time_seconds, double& compression_time_seconds, rank8_compression_stats_t& rank_stats, std::vector<index_t> permutation = std::vector<index_t>()) {
    kernel_time_seconds = -1.0;
    compression_time_seconds = -1.0;
    rank_stats = rank8_compression_stats_t();
    std::vector<value_t> res(header.nrows, 0);
    word_t rank_pair_bits;
    word_t rank8_delta_bits;
    word_t rank8_value_bits;
    word_t rank8_block_threads;
    bool dtans_permuted;
    word_t dtans_block_threads;
    word_t rank_reg_pair_bits;
    word_t rank_reg_delta_bits;
    word_t rank_reg_value_bits;
    word_t rank_reg_block_threads;
    word_t rank_sell_pair_bits;
    word_t rank_sell_slice_size;
    word_t rank_sell_delta_bits;
    word_t rank_sell_value_bits;
    word_t rank_sell_block_threads;
    word_t rank_multi_pair_bits;
    word_t rank_multi_rows_per_thread;
    word_t rank_multi_delta_bits;
    word_t rank_multi_value_bits;
    word_t rank_multi_block_threads;
    word_t rank_warp_row_pair_bits;
    word_t rank_warp_row_delta_bits;
    word_t rank_warp_row_value_bits;
    word_t rank_warp_row_block_threads;
    word_t rank_block_row_pair_bits;
    word_t rank_block_row_delta_bits;
    word_t rank_block_row_value_bits;
    word_t rank_fixed_pair_bits;
    word_t rank_fixed_chunk_words;
    word_t rank_fixed_delta_bits;
    word_t rank_fixed_value_bits;
    word_t rank_fixed_block_threads;
    word_t rank_row_delta_pair_bits;
    word_t rank_row_delta_rows_per_warp;
    word_t rank_row_delta_delta_bits;
    word_t rank_row_delta_value_bits;
    word_t rank_row_delta_block_threads;
    bool simple_csr_fixed_nnz;
    index_t simple_csr_elements_per_thread;
    word_t simple_csr_block_threads;
    bool rank8_permuted;
    bool rank_best_permuted;
    bool rank_best_all_exhaustive;
    bool rank_nn_best_exhaustive;
    bool rank_sell_best;
    rank_best_search_family_t rank_best_family;
    bool rank_best_family_exhaustive;
    rank_sell_best = parse_rank_sell_best_algorithm(algorithm);
    if (strcmp(algorithm, "COO") == 0) {
        CHECK_CALL(benchmark_cusparse_coo(alpha, beta, header, coo_row_ind, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds));
    } else if (strcmp(algorithm, "CSR") == 0) {
        CHECK_CALL(benchmark_cusparse_csr(alpha, beta, header, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds));
    } else if (strcmp(algorithm, "CSC") == 0) {
        CHECK_CALL(benchmark_cusparse_csc(alpha, beta, header, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds));
    } else if (parse_simple_csr_algorithm(algorithm, simple_csr_fixed_nnz, simple_csr_elements_per_thread, simple_csr_block_threads)) {
        CHECK_CALL(benchmark_simple_csr(alpha, beta, header, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds, simple_csr_fixed_nnz, simple_csr_elements_per_thread, simple_csr_block_threads));
        if (simple_csr_block_threads != 0) rank_stats.selected_config = algorithm;
    } else if (strcmp(algorithm, "SELL") == 0) {
        CHECK_CALL(benchmark_cusparse_sell(alpha, beta, header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds));
    } else if (strcmp(algorithm, "ELL") == 0) {
        CHECK_CALL(benchmark_cusparse_ell(alpha, beta, header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds));
    } else if (strcmp(algorithm, "CUSPARSE_BEST") == 0 || strcmp(algorithm, "cuSPARSE_BEST") == 0 || strcmp(algorithm, "CUSPARSE_AUTO") == 0) {
        CHECK_CALL(benchmark_cusparse_best_measured(alpha, beta, header, coo_row_ind, coo_col_ind, coo_val, row_lengths, csr_row_ptr, vec, res, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats.selected_config));
    } else if (parse_dtans_algorithm(algorithm, dtans_permuted, dtans_block_threads)) {
        CHECK_CALL(benchmark_dtANS(alpha, beta, header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds, dtans_permuted ? permutation : std::vector<index_t>(), dtans_block_threads));
        if (dtans_block_threads != 0) {
            rank_stats.selected_config = std::string(dtans_permuted ? "CSR-dtANS_PERMUTED" : "CSR-dtANS")
                + "_B" + std::to_string(dtans_block_threads);
        }
    } else if (parse_rank_warp_row_algorithm(algorithm, rank_warp_row_pair_bits, rank_warp_row_delta_bits, rank_warp_row_value_bits, rank_warp_row_block_threads)) {
        CHECK_CALL(benchmark_rank_row_group(alpha, beta, header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats, rank_warp_row_pair_bits, rank_warp_row_delta_bits, rank_warp_row_value_bits, false, rank_warp_row_block_threads));
    } else if (parse_rank_block_row_algorithm(algorithm, rank_block_row_pair_bits, rank_block_row_delta_bits, rank_block_row_value_bits)) {
        CHECK_CALL(benchmark_rank_row_group(alpha, beta, header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats, rank_block_row_pair_bits, rank_block_row_delta_bits, rank_block_row_value_bits, true));
    } else if (parse_rank_fixed_algorithm(algorithm, rank_fixed_pair_bits, rank_fixed_chunk_words, rank_fixed_delta_bits, rank_fixed_value_bits, rank_fixed_block_threads)) {
        CHECK_CALL(benchmark_rank_fixed(alpha, beta, header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats, rank_fixed_pair_bits, rank_fixed_chunk_words, rank_fixed_delta_bits, rank_fixed_value_bits, rank_fixed_block_threads));
    } else if (parse_rank_row_delta_algorithm(algorithm, rank_row_delta_pair_bits, rank_row_delta_rows_per_warp, rank_row_delta_delta_bits, rank_row_delta_value_bits, rank_row_delta_block_threads)) {
        CHECK_CALL(benchmark_rank_row_delta(alpha, beta, header, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats, rank_row_delta_pair_bits, rank_row_delta_rows_per_warp, rank_row_delta_delta_bits, rank_row_delta_value_bits, rank_row_delta_block_threads));
    } else if (rank_sell_best) {
        CHECK_CALL(benchmark_rank_sell_best(alpha, beta, header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats));
    } else if (parse_rank_sell_algorithm(algorithm, rank_sell_pair_bits, rank_sell_slice_size, rank_sell_delta_bits, rank_sell_value_bits, rank_sell_block_threads)) {
        CHECK_CALL(benchmark_rank_sell(alpha, beta, header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats, rank_sell_pair_bits, rank_sell_slice_size, rank_sell_delta_bits, rank_sell_value_bits, rank_sell_block_threads));
    } else if (parse_rank_nn_best_algorithm(algorithm, rank_nn_best_exhaustive)) {
        CHECK_CALL(benchmark_rank_nn_best_measured(alpha, beta, header, coo_row_ind, coo_col_ind, coo_val, row_lengths, csr_row_ptr, vec, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats, permutation, rank_nn_best_exhaustive));
    } else if (parse_rank_best_all_algorithm(algorithm, rank_best_all_exhaustive)) {
        CHECK_CALL(benchmark_rank_best_all_measured(alpha, beta, header, coo_row_ind, coo_col_ind, coo_val, row_lengths, csr_row_ptr, vec, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats, permutation, rank_best_all_exhaustive));
    } else if (parse_rank_family_best_algorithm(algorithm, rank_best_family, rank_best_family_exhaustive)) {
        CHECK_CALL(benchmark_rank_family_best_measured(alpha, beta, header, coo_row_ind, coo_col_ind, coo_val, row_lengths, csr_row_ptr, vec, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats, permutation, rank_best_family, rank_best_family_exhaustive));
    } else if (parse_rank_parallel_adaptive_algorithm(algorithm)) {
        CHECK_CALL(benchmark_rank_parallel_adaptive(alpha, beta, header, coo_row_ind, coo_col_ind, coo_val, row_lengths, csr_row_ptr, vec, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats, permutation));
    } else if (parse_rank_best_algorithm(algorithm, rank_best_permuted)) {
        CHECK_CALL(benchmark_rank_best_measured(alpha, beta, header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats, rank_best_permuted ? permutation : std::vector<index_t>()));
    } else if (parse_rank_reg_algorithm(algorithm, rank_reg_pair_bits, rank_reg_delta_bits, rank_reg_value_bits, rank_reg_block_threads)) {
        CHECK_CALL(benchmark_rank_reg(alpha, beta, header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats, rank_reg_pair_bits, rank_reg_delta_bits, rank_reg_value_bits, rank_reg_block_threads));
    } else if (parse_rank_multirow_algorithm(algorithm, rank_multi_pair_bits, rank_multi_rows_per_thread, rank_multi_delta_bits, rank_multi_value_bits, rank_multi_block_threads)) {
        CHECK_CALL(benchmark_rank8(alpha, beta, header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats, rank_multi_pair_bits, rank_multi_delta_bits, rank_multi_value_bits, std::vector<index_t>(), rank_multi_rows_per_thread, rank_multi_block_threads));
    } else if (parse_rank_algorithm(algorithm, rank_pair_bits, rank8_delta_bits, rank8_value_bits, rank8_permuted, rank8_block_threads)) {
        CHECK_CALL(benchmark_rank8(alpha, beta, header, row_lengths, csr_row_ptr, coo_col_ind, coo_val, vec, res, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats, rank_pair_bits, rank8_delta_bits, rank8_value_bits, rank8_permuted ? permutation : std::vector<index_t>(), 1, rank8_block_threads));
    } else {
        CudaContext context; // Make sure to still increase the CUDA context count
        std::cerr << "Invalid algorithm" << std::endl;
        return RETURN_ERROR;
    }

    return 0;
}

void print_benchmark_summary(const std::vector<benchmark_summary_t>& summary, const size_t measured_runs) {
    if (summary.empty()) return;

    double csr_seconds = -1.0;
    size_t csr_size = 0;
    for (const benchmark_summary_t& entry : summary) {
        if (entry.success && entry.algorithm == "CSR" && entry.total_seconds >= 0 && entry.size_bytes != (size_t)-1) {
            csr_seconds = entry.total_seconds;
            csr_size = entry.size_bytes;
            break;
        }
    }

    std::cerr << "Benchmark summary (" << measured_runs << " measured run"
              << (measured_runs == 1 ? "" : "s")
              << "; 1 cold-start run timed separately; dtANS/RANK time includes decomp+spmv):" << std::endl;
    std::cerr << std::left << std::setw(24) << "Algorithm"
              << std::setw(30) << "selected_config"
              << std::right << std::setw(16) << "total_s"
              << std::setw(16) << "avg_ms"
              << std::setw(16) << "cold_ms"
              << std::setw(18) << "speedup_vs_CSR"
              << std::setw(18) << "size_MB"
              << std::setw(22) << "compression_vs_CSR"
              << std::setw(18) << "base_128B_ops"
              << std::setw(18) << "escape_128B_ops"
              << std::setw(18) << "total_128B_est"
              << std::setw(16) << "compress_s"
              << std::endl;

    for (const benchmark_summary_t& entry : summary) {
        const std::string selected_config_text = entry.selected_config.empty()
            ? std::string("N/A")
            : entry.selected_config;
        std::cerr << std::left << std::setw(24) << entry.algorithm
                  << std::setw(30) << selected_config_text;
        if (!entry.success || entry.total_seconds < 0) {
            std::cerr << std::right << std::setw(16) << "N/A"
                      << std::setw(16) << "N/A"
                      << std::setw(16) << "N/A"
                      << std::setw(18) << "N/A"
                      << std::setw(18) << "N/A"
                      << std::setw(22) << "N/A"
                      << std::setw(18) << "N/A"
                      << std::setw(18) << "N/A"
                      << std::setw(18) << "N/A"
                      << std::setw(16) << "N/A"
                      << std::endl;
            continue;
        }

        std::cerr << std::right << std::fixed << std::setprecision(6)
                  << std::setw(16) << entry.total_seconds
                  << std::setw(16) << (entry.total_seconds * 1000.0 / measured_runs);
        if (entry.cold_start_seconds >= 0) {
            std::cerr << std::setw(16) << (entry.cold_start_seconds * 1000.0);
        } else {
            std::cerr << std::setw(16) << "N/A";
        }

        if (csr_seconds > 0 && entry.total_seconds > 0) {
            std::cerr << std::setw(17) << (csr_seconds / entry.total_seconds) << "x";
        } else {
            std::cerr << std::setw(18) << "N/A";
        }

        if (entry.size_bytes != (size_t)-1) {
            std::cerr << std::setw(18) << (entry.size_bytes / (1024.0 * 1024.0));
        } else {
            std::cerr << std::setw(18) << "N/A";
        }
        if (csr_size > 0 && entry.size_bytes > 0 && entry.size_bytes != (size_t)-1) {
            std::cerr << std::setw(21) << (static_cast<double>(csr_size) / entry.size_bytes) << "x";
        } else {
            std::cerr << std::setw(22) << "N/A";
        }
        if (entry.rank_escape_bytes != (size_t)-1) {
            std::cerr << std::setw(18) << entry.rank_base_128b_ops
                      << std::setw(18) << entry.rank_escape_warp_ops
                      << std::setw(18) << entry.rank_selection_score;
        } else {
            std::cerr << std::setw(18) << "N/A"
                      << std::setw(18) << "N/A"
                      << std::setw(18) << "N/A";
        }
        if (entry.compression_seconds >= 0) {
            std::cerr << std::setw(16) << entry.compression_seconds;
        } else {
            std::cerr << std::setw(16) << "N/A";
        }
        std::cerr << std::endl;
    }
}

void write_benchmark_csv_header(std::ostream& csv) {
    csv << "matrix,nrows,ncols,nnz,algorithm,selected_config,success,measured_runs,"
        << "kernel_total_s,kernel_avg_ms,cold_start_s,cold_start_ms,speedup_vs_CSR,"
        << "size_bytes,size_MB,compression_vs_CSR,"
        << "rank_base_128b_ops,rank_escape_128b_ops,rank_total_128b_est,"
        << "compress_s\n";
}

int initialize_benchmark_csv(const fs::path& csv_path) {
    std::ofstream csv(csv_path, std::ios::trunc);
    if (!csv) {
        std::cerr << "Failed to create CSV: " << csv_path << std::endl;
        return RETURN_ERROR;
    }

    write_benchmark_csv_header(csv);
    return RETURN_SUCCESS;
}

int write_benchmark_csv(
    const fs::path& csv_path,
    const fs::path& mtx_file,
    const fast_matrix_market::matrix_market_header& header,
    const size_t num_nonzeros,
    const std::vector<benchmark_summary_t>& summary,
    const size_t measured_runs
) {
    if (summary.empty()) return 0;

    double csr_seconds = -1.0;
    size_t csr_size = 0;
    for (const benchmark_summary_t& entry : summary) {
        if (entry.success && entry.algorithm == "CSR" && entry.total_seconds >= 0 && entry.size_bytes != (size_t)-1) {
            csr_seconds = entry.total_seconds;
            csr_size = entry.size_bytes;
            break;
        }
    }

    std::error_code error;
    const bool write_header = !fs::exists(csv_path, error) || fs::file_size(csv_path, error) == 0;

    std::ofstream csv(csv_path, std::ios::app);
    if (!csv) {
        std::cerr << "Failed to open CSV for writing: " << csv_path << std::endl;
        return RETURN_ERROR;
    }

    if (write_header) {
        write_benchmark_csv_header(csv);
    }

    csv << std::setprecision(12);
    for (const benchmark_summary_t& entry : summary) {
        const double avg_ms = entry.success && entry.total_seconds >= 0
            ? entry.total_seconds * 1000.0 / measured_runs
            : -1.0;
        const double speedup = csr_seconds > 0 && entry.total_seconds > 0
            ? csr_seconds / entry.total_seconds
            : -1.0;
        const double size_mb = entry.success && entry.size_bytes != (size_t)-1
            ? entry.size_bytes / (1024.0 * 1024.0)
            : -1.0;
        const double compression = csr_size > 0 && entry.size_bytes > 0 && entry.size_bytes != (size_t)-1
            ? static_cast<double>(csr_size) / entry.size_bytes
            : -1.0;

        csv << csv_escape(mtx_file.string()) << ","
            << header.nrows << ","
            << header.ncols << ","
            << num_nonzeros << ","
            << csv_escape(entry.algorithm) << ","
            << csv_escape(entry.selected_config) << ","
            << (entry.success ? "SUCCESS" : "FAILURE") << ","
            << measured_runs << ",";

        if (entry.success && entry.total_seconds >= 0) csv << entry.total_seconds;
        csv << ",";
        if (avg_ms >= 0) csv << avg_ms;
        csv << ",";
        if (entry.success && entry.cold_start_seconds >= 0) csv << entry.cold_start_seconds;
        csv << ",";
        if (entry.success && entry.cold_start_seconds >= 0) csv << entry.cold_start_seconds * 1000.0;
        csv << ",";
        if (speedup >= 0) csv << speedup;
        csv << ",";
        if (entry.success && entry.size_bytes != (size_t)-1) csv << entry.size_bytes;
        csv << ",";
        if (size_mb >= 0) csv << size_mb;
        csv << ",";
        if (compression >= 0) csv << compression;
        csv << ",";
        if (entry.rank_escape_bytes != (size_t)-1) csv << entry.rank_base_128b_ops;
        csv << ",";
        if (entry.rank_escape_bytes != (size_t)-1) csv << entry.rank_escape_warp_ops;
        csv << ",";
        if (entry.rank_escape_bytes != (size_t)-1) csv << entry.rank_selection_score;
        csv << ",";
        if (entry.compression_seconds >= 0) csv << entry.compression_seconds;
        csv << "\n";
    }

    std::cerr << "Wrote CSV results to " << csv_path << std::endl;
    return 0;
}

int write_matrix_directory_benchmark_csv(
    const fs::path& mtx_file,
    const fast_matrix_market::matrix_market_header& header,
    const size_t num_nonzeros,
    const std::vector<benchmark_summary_t>& summary,
    const size_t measured_runs
) {
    const fs::path csv_path = mtx_file.parent_path() / (mtx_file.stem().string() + "_benchmark_results.csv");
    return write_benchmark_csv(csv_path, mtx_file, header, num_nonzeros, summary, measured_runs);
}

size_t benchmark_summary_failure_count(const std::vector<benchmark_summary_t>& summary) {
    return std::count_if(summary.cbegin(), summary.cend(), [](const benchmark_summary_t& entry) {
        return !entry.success;
    });
}

uint32_t benchmark_random_seed(const std::string& matrix_descriptor) {
    const char* const seed_env = std::getenv("CSR_DTANS_RANDOM_X_SEED");
    uint32_t seed = 0;
    if (seed_env && seed_env[0] != '\0') {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(seed_env, &end, 10);
        if (end != seed_env) seed = (uint32_t)parsed;
    } else {
        std::random_device rd;
        seed = rd();
    }

    const size_t descriptor_hash = std::hash<std::string>{}(matrix_descriptor);
    seed ^= (uint32_t)descriptor_hash;
    seed ^= (uint32_t)(descriptor_hash >> 32);
    return seed;
}

std::vector<value_t> generate_random_vector(const size_t size, std::mt19937& gen) {
    std::uniform_real_distribution<value_t> dis(0.0, 1.0);
    std::vector<value_t> vec;
    vec.reserve(size);
    for (size_t i = 0; i < size; i++) {
        vec.push_back(dis(gen));
    }
    return vec;
}

int run_benchmark_for_descriptor(
    const std::string& matrix_descriptor,
    const size_t runs,
    const std::vector<std::string>& algorithms,
    std::vector<benchmark_summary_t>& benchmark_summary,
    fast_matrix_market::matrix_market_header& header,
    size_t& num_nonzeros
) {
    std::cerr << "Loading matrix: " << matrix_descriptor << std::endl;
    std::vector<index_t> coo_row_ind;
    std::vector<index_t> coo_col_ind;
    std::vector<value_t> coo_val;
    std::vector<index_t> row_lengths;
    std::vector<size_t> csr_row_ptr;
    {
        TimingContext timing("Loading matrix");
        CHECK_CALL(load_matrix(matrix_descriptor, header, coo_row_ind, coo_col_ind, coo_val, row_lengths, csr_row_ptr, num_nonzeros));
        assert(coo_row_ind.size() == (size_t)num_nonzeros);
        assert(coo_col_ind.size() == (size_t)num_nonzeros);
        assert(coo_val.size() == (size_t)num_nonzeros);
        assert(row_lengths.size() == (size_t)header.nrows);
        assert(csr_row_ptr.size() == (size_t)(header.nrows + 1));
    }

    const bool random_x_per_algorithm = !env_flag_explicitly_disabled("CSR_DTANS_RANDOM_X_PER_ALGORITHM");
    std::mt19937 random_x_gen(benchmark_random_seed(matrix_descriptor));
    std::vector<value_t> shared_vec;
    if (!random_x_per_algorithm) {
        TimingContext timing("Generating shared random vector");
        shared_vec = generate_random_vector((size_t)header.ncols, random_x_gen);
    }

    std::vector<index_t> permutation;
    {
        TimingContext timing("Determining permutation.");
        CHECK_CALL(determine_permutation(row_lengths, permutation));
    }

    std::cerr << "Rows: " << header.nrows << std::endl;
    std::cerr << "Average row: " << (double)num_nonzeros / header.nrows << std::endl;
    std::cerr << "Longest row: " << *std::max_element(row_lengths.cbegin(), row_lengths.cend()) << std::endl;
    std::cerr << "Shortest row: " << *std::min_element(row_lengths.cbegin(), row_lengths.cend()) << std::endl;

    value_t alpha = 1.0, beta = 0.0;

    const std::size_t measured_runs = 1 + runs;
    benchmark_summary.clear();
    benchmark_summary.reserve(algorithms.size());
    for (const std::string& algorithm : algorithms) {
        std::vector<value_t> algorithm_vec;
        if (random_x_per_algorithm) {
            TimingContext timing("Generating random vector for algorithm " + algorithm);
            algorithm_vec = generate_random_vector((size_t)header.ncols, random_x_gen);
        }
        const std::vector<value_t>& vec = random_x_per_algorithm ? algorithm_vec : shared_vec;
        TimingContext timing("Running benchmark for algorithm " + algorithm);
        size_t size = -1;
        double kernel_time_seconds = -1.0;
        double cold_start_seconds = -1.0;
        double compression_time_seconds = -1.0;
        rank8_compression_stats_t rank_stats;
        benchmark_runtime_clear_cold_start_seconds();
        bool success = (benchmark(algorithm.c_str(), alpha, beta, header, coo_row_ind, coo_col_ind, coo_val, row_lengths, csr_row_ptr, vec, size, runs, kernel_time_seconds, compression_time_seconds, rank_stats, permutation) == 0);
        cold_start_seconds = benchmark_runtime_cold_start_seconds();
        if (!success) {
            reset_cuda_after_failed_algorithm(algorithm);
        }
        const std::string selected_config = success
            ? selected_rank_best_config_name(algorithm, rank_stats)
            : "";
        benchmark_summary.push_back({
            .algorithm = algorithm,
            .selected_config = selected_config,
            .success = success,
            .total_seconds = kernel_time_seconds,
            .cold_start_seconds = cold_start_seconds,
            .compression_seconds = compression_time_seconds,
            .size_bytes = size,
            .rank_escape_bytes = rank_stats.escape_bytes,
            .rank_delta_escape_bytes = rank_stats.delta_escape_bytes,
            .rank_value_escape_bytes = rank_stats.value_escape_bytes,
            .rank_base_128b_ops = rank_stats.packed_warp_ops,
            .rank_escape_warp_ops = rank_stats.escape_warp_ops,
            .rank_selection_score = rank_stats.selection_score
        });
        std::cout << algorithm << " "
        << (success ? "SUCCESS" : "FAILURE") << " "
        << (size == -1 ? "N/A" : std::to_string(size));
        if (!selected_config.empty()) {
            std::cout << " selected_config=" << selected_config;
        }
        std::cout << std::endl;
    }

    print_benchmark_summary(benchmark_summary, measured_runs);

    return RETURN_SUCCESS;
}

int main(int argc, char* argv[] ) {
    std::ios_base::sync_with_stdio(false);

    if (argc < 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <matrix descriptor | directory | MM,directory> <additional runs>"
                  << " [--gpus N] [--devices id0,id1,...] <algorithms>" << std::endl;
        return RETURN_ERROR;
    }

    const std::string input = argv[1];
    const std::size_t runs = std::stoul(argv[2]);
    const std::size_t measured_runs = 1 + runs;
    size_t requested_gpu_count = 0;
    std::vector<int> requested_devices;
    std::vector<std::string> algorithms;
    algorithms.reserve(argc - 3);
    for (int i = 3; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--gpus") {
            if (i + 1 >= argc) {
                std::cerr << "--gpus requires a positive integer." << std::endl;
                return RETURN_ERROR;
            }
            if (!parse_size_t_arg(argv[++i], requested_gpu_count) || requested_gpu_count == 0) {
                std::cerr << "Invalid --gpus value: " << argv[i] << std::endl;
                return RETURN_ERROR;
            }
        } else if (arg.starts_with("--gpus=")) {
            const std::string value = arg.substr(std::strlen("--gpus="));
            if (!parse_size_t_arg(value, requested_gpu_count) || requested_gpu_count == 0) {
                std::cerr << "Invalid --gpus value: " << value << std::endl;
                return RETURN_ERROR;
            }
        } else if (arg == "--devices") {
            if (i + 1 >= argc) {
                std::cerr << "--devices requires a comma-separated CUDA device list." << std::endl;
                return RETURN_ERROR;
            }
            if (!parse_cuda_device_list(argv[++i], requested_devices)) {
                std::cerr << "Invalid --devices value: " << argv[i] << std::endl;
                return RETURN_ERROR;
            }
        } else if (arg.starts_with("--devices=")) {
            const std::string value = arg.substr(std::strlen("--devices="));
            if (!parse_cuda_device_list(value, requested_devices)) {
                std::cerr << "Invalid --devices value: " << value << std::endl;
                return RETURN_ERROR;
            }
        } else {
            algorithms.emplace_back(arg);
        }
    }
    if (algorithms.empty()) {
        std::cerr << "No algorithms specified." << std::endl;
        return RETURN_ERROR;
    }

    fs::path directory;
    if (!input_directory(input, directory)) {
        if (!requested_devices.empty() || requested_gpu_count > 0) {
            const int device_count = available_cuda_device_count();
            std::vector<int> active_devices;
            CHECK_CALL(select_cuda_devices(device_count, requested_devices, requested_gpu_count, active_devices));
            CHECK_CUDA(cudaSetDevice(active_devices.front()));
            std::cerr << "Using CUDA device " << active_devices.front()
                      << " for single-matrix benchmark." << std::endl;
        }
        std::vector<benchmark_summary_t> benchmark_summary;
        fast_matrix_market::matrix_market_header header;
        size_t num_nonzeros = 0;
        return run_benchmark_for_descriptor(matrix_descriptor_from_input(input), runs, algorithms, benchmark_summary, header, num_nonzeros);
    }

    std::vector<fs::path> mtx_files = find_mtx_files(directory);
    if (mtx_files.empty()) {
        std::cerr << "No .mtx files found under directory: " << directory << std::endl;
        return RETURN_ERROR;
    }

    std::cerr << "Found " << mtx_files.size() << " .mtx files under " << directory << std::endl;
    std::error_code current_path_error;
    const fs::path aggregate_csv_path = make_unique_csv_path(
        fs::current_path(current_path_error),
        "all_mtx_benchmark_results"
    );
    if (current_path_error) {
        std::cerr << "Warning: failed to determine current directory: "
                  << current_path_error.message() << std::endl;
    }
    CHECK_CALL(initialize_benchmark_csv(aggregate_csv_path));
    std::cerr << "Writing aggregate CSV results to " << aggregate_csv_path << std::endl;

    const int device_count = available_cuda_device_count();
    std::vector<int> active_devices;
    CHECK_CALL(select_cuda_devices(device_count, requested_devices, requested_gpu_count, active_devices));
    const size_t worker_count = std::min<size_t>(active_devices.size(), mtx_files.size());
    std::vector<int> worker_devices(active_devices.begin(), active_devices.begin() + worker_count);
    std::cerr << "Launching " << worker_count << " GPU worker"
              << (worker_count == 1 ? "" : "s")
              << " using device";
    if (worker_devices.size() == 1) {
        std::cerr << " " << worker_devices.front();
    } else {
        std::cerr << "s";
        for (const int device : worker_devices) std::cerr << " " << device;
    }
    std::cerr << " (" << device_count << " visible CUDA device"
              << (device_count == 1 ? "" : "s") << ")." << std::endl;

    std::atomic<size_t> next_matrix_index {0};
    std::atomic<size_t> written_matrices {0};
    std::atomic<size_t> skipped_matrices {0};
    std::mutex aggregate_csv_mutex;

    auto worker = [&](const int device_id) {
        while (true) {
            const size_t matrix_index = next_matrix_index.fetch_add(1);
            if (matrix_index >= mtx_files.size()) break;

            const fs::path mtx_file = mtx_files[matrix_index];
            CHECK_CUDA(cudaSetDevice(device_id));
            std::cerr << "GPU " << device_id << " processing matrix "
                      << (matrix_index + 1) << "/" << mtx_files.size()
                      << ": " << mtx_file << std::endl;

            std::vector<benchmark_summary_t> benchmark_summary;
            fast_matrix_market::matrix_market_header header;
            size_t num_nonzeros = 0;
            const std::string descriptor = "MM," + mtx_file.string();
            int status = RETURN_ERROR;
            try {
                CHECK_CUDA(cudaSetDevice(device_id));
                status = run_benchmark_for_descriptor(descriptor, runs, algorithms, benchmark_summary, header, num_nonzeros);
            } catch (const std::exception& exception) {
                std::cerr << "Warning: benchmark threw an exception for " << mtx_file
                          << " on GPU " << device_id << ": " << exception.what() << std::endl;
            } catch (...) {
                std::cerr << "Warning: benchmark threw an unknown exception for " << mtx_file
                          << " on GPU " << device_id << std::endl;
            }

            if (status != 0 || benchmark_summary.empty()) {
                skipped_matrices++;
                std::cerr << "Warning: skipping " << mtx_file
                          << " because loading failed or no benchmark rows were produced." << std::endl;
                continue;
            }

            const size_t failed_algorithms = benchmark_summary_failure_count(benchmark_summary);
            if (failed_algorithms > 0) {
                std::cerr << "Warning: " << failed_algorithms
                          << " algorithm row" << (failed_algorithms == 1 ? "" : "s")
                          << " failed for " << mtx_file
                          << "; writing CSV rows for successful and failed algorithms." << std::endl;
            }

            if (write_matrix_directory_benchmark_csv(mtx_file, header, num_nonzeros, benchmark_summary, measured_runs) != 0) {
                skipped_matrices++;
                std::cerr << "Warning: failed to write per-matrix CSV for " << mtx_file << std::endl;
                continue;
            }

            {
                std::lock_guard<std::mutex> lock(aggregate_csv_mutex);
                if (write_benchmark_csv(aggregate_csv_path, mtx_file, header, num_nonzeros, benchmark_summary, measured_runs) != 0) {
                    skipped_matrices++;
                    std::cerr << "Warning: failed to write aggregate CSV for " << mtx_file << std::endl;
                    continue;
                }
            }

            written_matrices++;
        }
        return RETURN_SUCCESS;
    };

    std::vector<std::future<int>> futures;
    futures.reserve(worker_count);
    for (size_t worker_id = 0; worker_id < worker_count; worker_id++) {
        const int device_id = worker_devices[worker_id];
        futures.push_back(std::async(std::launch::async, worker, device_id));
    }
    for (std::future<int>& future : futures) {
        CHECK_CALL(future.get());
    }

    const size_t written_count = written_matrices.load();
    const size_t skipped_count = skipped_matrices.load();
    std::cerr << "Directory benchmark finished. Wrote " << written_count
              << " matrix result set" << (written_count == 1 ? "" : "s")
              << ", skipped " << skipped_count << "." << std::endl;
    std::cerr << "Aggregate CSV: " << aggregate_csv_path << std::endl;

    return written_count > 0 ? RETURN_SUCCESS : RETURN_ERROR;
}
