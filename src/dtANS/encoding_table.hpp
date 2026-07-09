#ifndef ENCODING_TABLE_HPP
#define ENCODING_TABLE_HPP

#include <unordered_map>
#include <optional>
#include <cassert>
#include <vector>
#include <random>

template<typename payload_t>
class EncodingTable;

#include "CSR-dtANS/dtANS_matrix.hpp"
#include "dtANS/pack.hpp"

#include "CUDA/platform.h"
#include "table.h"
#include "data_structures/distribution.hpp"

template<typename payload_t>
class EncodingTable {
    public:
        EncodingTable(const Distribution<payload_t>& distribution) {
            assert(distribution.size() == DECODING_TABLE_SIZE);

            escape_indices.resize(distribution.get_escaped());
            std::iota(escape_indices.begin(), escape_indices.end(), 0);

            std::vector<word_t> permutation(DECODING_TABLE_SIZE - distribution.get_escaped());
            std::iota(permutation.begin(), permutation.end(), distribution.get_escaped());
            std::random_device rd;
            std::mt19937 g(rd());
            std::shuffle(permutation.begin(), permutation.end(), g);

            word_t offset = 0;
            for (const auto& [payload, base] : distribution) {
                assert(base > 0);
                std::vector<word_t> offsets; offsets.reserve(base);
                for (word_t i = 0; i < base; i++){
                    word_t digit = permutation[offset + i];
                    offsets.push_back(digit);
                }
                inverse_decoding_table[payload] = offsets;
                offset += base;
            }
        }

        template<typename decoding_table_entry_t>
        int fill_decoding_table(decoding_table_t<decoding_table_entry_t>& table, const std::function< decoding_table_entry_t(word_t, word_t, payload_t) >& pack_entry) const {
            for (word_t digit = 0; digit < escape_indices.size(); digit++) {
                table[escape_indices[digit]] = pack_entry(digit, escape_indices.size(), payload_t());
            }
            for (const auto& [payload, entries] : inverse_decoding_table) {
                for (word_t digit = 0; digit < entries.size(); digit++) {
                    table[entries[digit]] = pack_entry(digit, entries.size(), payload);
                }
            }
            return 0;
        }

        bool is_escaped(const payload_t& value) const {
            return inverse_decoding_table.find(value) == inverse_decoding_table.end();
        }

        word_t get_escaped() const {
            return escape_indices.size();
        }

        const std::vector<word_t>& get_indices(const payload_t& value) const {
            auto it = inverse_decoding_table.find(value);
            return it == inverse_decoding_table.end() ? escape_indices : it->second;
        }

    private:
        std::unordered_map<payload_t, std::vector<word_t>> inverse_decoding_table;
        std::vector<word_t> escape_indices;
};

#endif // ENCODING_TABLE_HPP