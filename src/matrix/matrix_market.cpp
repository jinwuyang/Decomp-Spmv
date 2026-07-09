#include <fstream>
#include <execution>
#include <cassert>
#include <ranges>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "data_structures/blocked_array.hpp"
#include "data_structures/counting_iterator.hpp"
#include "matrix/matrix_market.hpp"
#include "matrix/coo.hpp"

#include "return_codes.h"
#include "timing_context.hpp"

int read_matrix_market(const char* filename, fast_matrix_market::matrix_market_header& header, std::vector<index_t>& coo_row_ind, std::vector<index_t>& coo_col_ind, std::vector<value_t>& coo_val, std::vector<index_t>& row_lengths, std::vector<size_t>& csr_row_ptr, size_t& num_nonzeros) {
    assert(coo_row_ind.empty());
    assert(coo_col_ind.empty());
    assert(coo_val.empty());
    assert(row_lengths.empty());
    assert(csr_row_ptr.empty());

    constexpr size_t chunks = 128;

    fast_matrix_market::read_options options = { .generalize_symmetry = (bool)GENERALIZE_SYMMETRY };

    std::ifstream file(filename);
    if (!file) {
        std::cerr << "Failed to open file: " << filename << std::endl;
        return RETURN_ERROR;
    }

    fast_matrix_market::read_header(file, header);
    num_nonzeros = fast_matrix_market::get_storage_nnz(header, options);

    if (header.nrows > 0xFFFFFFFFU || header.ncols > 0xFFFFFFFFU) {
        std::cerr << "Matrix dimensions exceed 32-bit limits." << std::endl;
        return RETURN_ERROR;
    }
    std::cerr << "Allocating space for " << num_nonzeros << " non-zeros." << std::endl;
    BlockedArray<coo_entry_t, 1 << 20> coo_entries(num_nonzeros);

    {
        TimingContext timing("Reading matrix with " + std::to_string(header.nrows) + " rows, " + std::to_string(header.ncols) + " cols and " + std::to_string(header.nnz) + " nonzeros");
        auto handler = fast_matrix_market::tuple_parse_handler<index_t, value_t, decltype(coo_entries)::iterator>(coo_entries.begin());
        fast_matrix_market::read_matrix_market_body(file, header, handler, 1, options);
    }

    std::vector<size_t> block_borders(chunks + 1);
    std::vector<size_t> row_borders(chunks + 1);
    size_t coo_base = coo_entries.block_count() / chunks;
    size_t coo_rem  = coo_entries.block_count() % chunks;
    size_t row_base = header.nrows / chunks;
    size_t row_rem  = header.nrows % chunks;

    block_borders[0] = 0;
    row_borders[0] = 0;
    for (int i = 0; i < chunks; ++i) {
        block_borders[i + 1] = block_borders[i] + coo_base + (i < coo_rem ? 1 : 0);
        row_borders[i + 1] = row_borders[i] + row_base + (i < row_rem ? 1 : 0);
    }
    assert(block_borders[chunks] == coo_entries.block_count());
    assert(row_borders[chunks] == (size_t)header.nrows);

    std::cerr << "Building histograms of row indices." << std::endl;
    std::array<std::vector<index_t>, chunks> row_histograms;

    {
        TimingContext timing("Building histograms.");
        std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator((int)chunks),
            [&](int chunk_id) {
                row_histograms[chunk_id].resize(header.nrows, 0);

                for (size_t block_idx = block_borders[chunk_id]; block_idx < block_borders[chunk_id + 1]; block_idx++) {
                    coo_entry_t* block_it = coo_entries.block(block_idx);
                    coo_entry_t* block_end = block_it + coo_entries.block_size(block_idx);
                    while (block_it != block_end) {
                        row_histograms[chunk_id][block_it->row]++;
                        block_it++;
                    }
                }
            }
        );
    }


    std::vector<size_t> chunks_nnz(chunks, 0);
    {
        TimingContext timing("Merging histograms");
        row_lengths.resize(header.nrows, 0);
        csr_row_ptr.resize(header.nrows + 1, 0);
        std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator((int)chunks),
            [&](int chunk_id) {
                size_t row_start = row_borders[chunk_id];
                size_t row_end = row_borders[chunk_id + 1];

                size_t chunk_nnz = 0;
                for (size_t row = row_start; row < row_end; row++) {
                    size_t row_nnz = 0;
                    for (int t = 0; t < chunks; t++) {
                        size_t current_nnz = row_histograms[t][row];
                        row_histograms[t][row] = row_nnz;
                        row_nnz += current_nnz;
                    }
                    chunk_nnz += row_nnz;
                    csr_row_ptr[row + 1] = chunk_nnz;
                    row_lengths[row] = row_nnz;
                }
                chunks_nnz[chunk_id] = chunk_nnz;
            }
        );
        size_t total_nnz = 0;
        for (int i = 0; i < chunks; i++) {
            size_t current_nnz = chunks_nnz[i];
            chunks_nnz[i] = total_nnz;
            total_nnz += current_nnz;
        }
        assert(total_nnz == num_nonzeros);
    }

    {
        TimingContext timing("Adjusting csr_row_ptr");
        std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator((int)chunks),
            [&](int chunk_id) {
                size_t row_start = row_borders[chunk_id];
                size_t row_end = row_borders[chunk_id + 1];

                for (size_t row = row_start; row < row_end; row++) {
                    csr_row_ptr[row + 1] += chunks_nnz[chunk_id];
                }
            }
        );
        assert(csr_row_ptr[header.nrows] == num_nonzeros);
    }

    BlockedArray<coo_entry_t, 1 << 20> coo_entries_sorted(num_nonzeros);
    {
        TimingContext timing("Sorting entries by row");
        std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator(chunks),
            [&](int chunk_id) {
                if (block_borders[chunk_id] == block_borders[chunk_id + 1]) return;
                coo_entry_t* first = coo_entries.block(block_borders[chunk_id]);
                coo_entry_t* last = coo_entries.block(block_borders[chunk_id + 1] - 1) + coo_entries.block_size(block_borders[chunk_id + 1] - 1);

                std::sort(first, last);

                for (size_t block_idx = block_borders[chunk_id]; block_idx < block_borders[chunk_id + 1]; block_idx++) {
                    coo_entry_t* block_it = coo_entries.block(block_idx);
                    coo_entry_t* block_end = block_it + coo_entries.block_size(block_idx);
                    while (block_it != block_end) {
                        assert(block_it->row < (index_t)header.nrows);
                        assert(csr_row_ptr[block_it->row] + row_histograms[chunk_id][block_it->row] < num_nonzeros);
                        coo_entries_sorted[csr_row_ptr[block_it->row] + row_histograms[chunk_id][block_it->row]] = *block_it;
                        row_histograms[chunk_id][block_it->row]++;
                        block_it++;
                    }
                    coo_entries.erase_block(block_idx);
                }
                row_histograms[chunk_id].clear();
            }
        );
    }

    {
        TimingContext timing("Sorting entries by column");
        std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator(header.nrows),
            [&](int row_id) {
                std::sort(
                    coo_entries_sorted.begin() + csr_row_ptr[row_id], coo_entries_sorted.begin() + csr_row_ptr[row_id + 1]
                );
            }
        );
    }

    BlockedArray<index_t, 1 << 20> temp_coo_row_ind(num_nonzeros);
    BlockedArray<index_t, 1 << 20> temp_coo_col_ind(num_nonzeros);
    BlockedArray<value_t, 1 << 20> temp_coo_val(num_nonzeros);

    {
        TimingContext timing("Extracting COO arrays");
        std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator(coo_entries_sorted.block_count()),
            [&](size_t block_idx) {
                size_t block_size = coo_entries_sorted.block_size(block_idx);
                for (size_t j = block_idx * coo_entries_sorted.size_of_block(); j < block_idx * coo_entries_sorted.size_of_block() + block_size; j++) {
                    temp_coo_row_ind[j] = coo_entries_sorted[j].row;
                    temp_coo_col_ind[j] = coo_entries_sorted[j].col;
                    temp_coo_val[j] = coo_entries_sorted[j].val;
                }
                coo_entries_sorted.erase_block(block_idx);
            }
        );
    }

    coo_row_ind.reserve(num_nonzeros);
    coo_col_ind.reserve(num_nonzeros);
    coo_val.reserve(num_nonzeros);
    {
        TimingContext timing("Finalizing COO arrays");
        std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator(3),
            [&](int task) {
                switch (task) {
                    case 0:
                        for (size_t block = 0; block < temp_coo_row_ind.block_count(); block++) {
                            coo_row_ind.insert(coo_row_ind.end(), temp_coo_row_ind.block(block),
                                            temp_coo_row_ind.block(block) + temp_coo_row_ind.block_size(block));
                            temp_coo_row_ind.erase_block(block);
                        }
                        break;
                    case 1:
                        for (size_t block = 0; block < temp_coo_col_ind.block_count(); block++) {
                            coo_col_ind.insert(coo_col_ind.end(), temp_coo_col_ind.block(block),
                                            temp_coo_col_ind.block(block) + temp_coo_col_ind.block_size(block));
                            temp_coo_col_ind.erase_block(block);
                        }
                        break;
                    case 2:
                        for (size_t block = 0; block < temp_coo_val.block_count(); block++) {
                            coo_val.insert(coo_val.end(), temp_coo_val.block(block),
                                            temp_coo_val.block(block) + temp_coo_val.block_size(block));
                            temp_coo_val.erase_block(block);
                        }
                        break;
                }
            }
        );
    }

    assert(coo_row_ind.size() == num_nonzeros);
    assert(coo_col_ind.size() == num_nonzeros);
    assert(coo_val.size() == num_nonzeros);

    return 0;
}