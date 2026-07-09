#ifndef UTILS_HPP
#define UTILS_HPP

#include <cstddef>
#include <vector>
#include <cstdint>
#include <execution>
#include <unistd.h>

#include "data_structures/blocked_array.hpp"
#include "data_structures/counting_iterator.hpp"

template<typename in_iterator_t, typename out_iterator_t>
void parallel_inplace_sort(in_iterator_t first, in_iterator_t last, out_iterator_t out) {
    size_t chunks = 32; // Must be power of two

    using value_type = typename std::iterator_traits<in_iterator_t>::value_type;

    std::vector<BlockedArray<value_type, 1 << 20>> data;

    size_t n = last - first;

    std::vector<size_t> element_borders(chunks + 1);
    size_t element_base = n / chunks;
    size_t element_rem  = n % chunks;

    element_borders[0] = 0;
    for (int i = 0; i < chunks; ++i) {
        element_borders[i + 1] = element_borders[i] + element_base + (i < element_rem ? 1 : 0);
    }
    assert(element_borders[chunks] == n);

    for (size_t chunk = 0; chunk < chunks; ++chunk) {
        data.emplace_back(element_borders[chunk + 1] - element_borders[chunk]);
    }
    
    std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator(chunks),
        [&](uint32_t chunk){
            for (size_t i = element_borders[chunk]; i < element_borders[chunk + 1]; ++i) {
                data[chunk][i - element_borders[chunk]] = *(first + i);
            }
            std::sort(data[chunk].begin(), data[chunk].end());
        }
    );

    while (chunks > 1) {
        chunks /= 2;
        std::vector<BlockedArray<value_type, 1 << 20>> new_data;
        for (size_t chunk = 0; chunk < chunks; ++chunk) {
            new_data.emplace_back(data[2 * chunk].size() + data[2 * chunk + 1].size());
        }
        std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator(chunks),
            [&](uint32_t chunk){
                size_t idx1 = 0, idx2 = 0, out_idx = 0;
                size_t left_block = 0, right_block = 0;
                BlockedArray<value_type, 1 << 20>& left = data[2 * chunk];
                BlockedArray<value_type, 1 << 20>& right = data[2 * chunk + 1];
                BlockedArray<value_type, 1 << 20>& out = new_data[chunk];

                while (idx1 < left.size() && idx2 < right.size()) {
                    assert(left_block < left.block_count());
                    assert(right_block < right.block_count());
                    assert(out_idx < out.size());
                    if (left[idx1] <= right[idx2]) {
                        out[out_idx++] = left[idx1++];
                        if (idx1 == left_block * left.size_of_block() + left.block_size(left_block)) {
                            left.erase_block(left_block);
                            left_block++;
                        }
                    } else {
                        out[out_idx++] = right[idx2++];
                        if (idx2 == right_block * right.size_of_block() + right.block_size(right_block)) {
                            right.erase_block(right_block);
                            right_block++;
                        }
                    }
                }
                assert(left_block == left.block_count() || right_block == right.block_count());
                while (idx1 < left.size()) {
                    out[out_idx++] = left[idx1++];
                    if (idx1 == left_block * left.size_of_block() + left.block_size(left_block)) {
                        left.erase_block(left_block);
                        left_block++;
                    }
                }
                assert(idx1 == left.size());
                assert(left_block == left.block_count());
                while (idx2 < right.size()) {
                    out[out_idx++] = right[idx2++];
                    if (idx2 == right_block * right.size_of_block() + right.block_size(right_block)) {
                        right.erase_block(right_block);
                        right_block++;
                    }
                }
                assert(idx2 == right.size());
                assert(right_block == right.block_count());
                assert(out_idx == out.size());
            }
        );
        data = std::move(new_data);
    }

    // TODO: do this in last merge step, to avoid one pass over the data
    assert(data.size() == 1);
    for (size_t block = 0; block < data[0].block_count(); block++) {
        size_t block_size = data[0].block_size(block);
        for (size_t i = block * data[0].size_of_block(); i < block * data[0].size_of_block() + block_size; i++) {
            *(out + i) = data[0][i];
        }
        data[0].erase_block(block);
    }
}

#endif // UTILS_HPP