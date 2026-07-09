#ifndef CODING_TABLE_BUILDER_HPP
#define CODING_TABLE_BUILDER_HPP

#include <cstddef>

template<typename symbol_t, size_t slots, size_t max_slots_per_symbol, typename IsInfeasible>
class CodingTableBuilder;

#include "data_structures/blocked_array.hpp"
#include "data_structures/distribution.hpp"
#include "dtANS/encoding_table.hpp"

#include "utils.hpp"
#include "return_codes.h"
#include "timing_context.hpp"

template<typename symbol_t, size_t slots, size_t max_slots_per_symbol, typename IsInfeasible>
class CodingTableBuilder {
    private:
        std::vector<std::pair<symbol_t, size_t>> counts;
        size_t counts_sum = 0;
        std::vector<symbol_t> unique_samples; // At most <slots> many
        size_t escaped = 0;
        static constexpr IsInfeasible is_infeasible{};

        static int approximate(const Distribution<symbol_t>& distribution, Distribution<symbol_t>& approximation) {
            assert(approximation.empty());
            if (distribution.distinct() > slots) { // There has to be at least one slot for each utilized key
                return 1;
            }

            approximation = Distribution<symbol_t>(slots > distribution.distinct() * max_slots_per_symbol ? slots - distribution.distinct() * max_slots_per_symbol : size_t(0)); // max not possible due to unsigned type

            std::vector<std::pair<double, symbol_t>> buy_vector, sell_vector;
            buy_vector.reserve(distribution.distinct());
            sell_vector.reserve(distribution.distinct());

            auto derivative = [&](const size_t& current_slots, const size_t& step, const size_t& count) {
                if (current_slots + step == 0 || current_slots + step > max_slots_per_symbol) {
                    return -std::numeric_limits<double>::infinity();
                }
                if (count == 0) {
                    return 0.0;
                }
                if (current_slots == 0) {
                    assert(current_slots + step > 0);
                    return std::numeric_limits<double>::infinity();
                }
                return log2(static_cast<double>(current_slots + step) / current_slots) * count;
            };

            priority_queue<symbol_t, double> buy, sell;
            auto update_price = [&derivative, &approximation, &distribution, &buy, &sell](const symbol_t& symbol) {
                buy.update(symbol, derivative(approximation[symbol], -1, distribution[symbol]));
                sell.update(symbol, derivative(approximation[symbol], +1, distribution[symbol]));
            };

            double sell_escape, buy_escape;
            auto update_escape = [&derivative, &distribution, &approximation, &buy_escape, &sell_escape]() {
                buy_escape = derivative(approximation.escaped, -1, distribution.escaped);
                sell_escape = derivative(approximation.escaped, +1, distribution.escaped);
            };

            auto compute_slots = [&distribution](const size_t& symbol_count) {
                assert(symbol_count > 0);
                double perfect_slots = static_cast<double>(symbol_count) / distribution.size() * slots;
                assert(perfect_slots > 0);
                size_t actual_slots = std::min(static_cast<size_t>(std::floor(perfect_slots)), max_slots_per_symbol);
                assert(actual_slots >= 0);
                return actual_slots;
            };

            for (const auto& [symbol, symbol_count] : distribution) {
                approximation.set(symbol, compute_slots(symbol_count));
                update_price(symbol);
            }
            if (distribution.escaped > 0) approximation.set_escaped(compute_slots(distribution.escaped));
            update_escape();

            auto sell_slot = [&sell,&approximation,&update_price,&sell_escape,&update_escape]() {
                assert(!sell.empty() || sell_escape > -std::numeric_limits<double>::infinity());
                symbol_t symbol;
                double old_price = -std::numeric_limits<double>::infinity();
                if (!sell.empty()) sell.top(symbol, old_price);
                if (old_price < sell_escape) {
                    approximation.set_escaped(approximation.escaped + 1);
                    update_escape();
                    return std::optional<symbol_t>(std::nullopt);
                }
                approximation.set(symbol, approximation[symbol] + 1);
                update_price(symbol);
                return std::optional<symbol_t>(symbol);
            };

            auto buy_slot = [&buy,&approximation,&update_price,&buy_escape,&update_escape]() {
                assert(!buy.empty() || buy_escape > -std::numeric_limits<double>::infinity());
                symbol_t symbol;
                double old_price = -std::numeric_limits<double>::infinity();
                if (!buy.empty()) buy.top(symbol, old_price);
                if (old_price < buy_escape) {
                    approximation.set_escaped(approximation.escaped - 1);
                    update_escape();
                    return std::optional<symbol_t>(std::nullopt);
                }
                approximation.set(symbol, approximation[symbol] - 1);
                update_price(symbol);
                return std::optional<symbol_t>(symbol);
            };

            if (distribution.distinct()) {
                while (approximation.size() < slots) sell_slot();

                assert(slots == approximation.size());

                while (true) {
                    // We have to buy first because selling is not possible sometimes
                    std::optional<symbol_t> buy_symbol = buy_slot();
                    std::optional<symbol_t> sell_symbol = sell_slot();
                    if (buy_symbol == sell_symbol) break;
                }
            }

            assert(slots == approximation.size());

            return 0;
        }

        int compute_coding_table_distribution(Distribution<symbol_t>& approximation, double escape_cost) const {
            assert(approximation.empty());
            const size_t symbol_count = counts_sum + escaped + unique_samples.size();

            std::vector<std::pair<symbol_t, size_t>> top_counts;
            top_counts.reserve(slots);

            size_t top_counts_sum = 0;
            size_t distribution_escaped = escaped;

            {
                std::priority_queue<std::pair<symbol_t, size_t>, std::vector<std::pair<symbol_t, size_t>>, std::greater<std::pair<symbol_t, size_t>>> top_counts_pq(
                    std::greater<std::pair<symbol_t, size_t>>(),
                    std::move(top_counts)
                );

                for (const auto& [symbol, symbol_count] : counts) {
                    assert(symbol_count >= 2);
                    assert(!is_infeasible(symbol));
                    if (top_counts_pq.size() < slots) {
                        top_counts_pq.push({symbol, symbol_count});
                        top_counts_sum += symbol_count;
                    } else if (symbol_count > top_counts_pq.top().second) {
                            distribution_escaped += top_counts_pq.top().second;
                            top_counts_sum += symbol_count - top_counts_pq.top().second;
                            top_counts_pq.pop();
                            top_counts_pq.push({symbol, symbol_count});
                    } else {
                        distribution_escaped += symbol_count;
                    }
                }
                assert(top_counts_sum + distribution_escaped == counts_sum + escaped);

                for (const auto& unique_sample : unique_samples) {
                    if (top_counts_pq.size() < slots) {
                        top_counts_pq.push({unique_sample, 1});
                        top_counts_sum += 1;
                    } else {
                        distribution_escaped += 1;
                    }
                }
                assert(top_counts_sum + distribution_escaped == symbol_count);

                assert(top_counts_pq.size() <= slots);

                top_counts = std::vector<std::pair<symbol_t, size_t>>();
                top_counts.reserve(top_counts_pq.size());
                while (!top_counts_pq.empty()) {
                    top_counts.push_back(top_counts_pq.top());
                    top_counts_pq.pop();
                }

                assert(top_counts.size() <= slots);
            }

            std::sort(std::execution::par_unseq, top_counts.begin(), top_counts.end(), [](const auto& a, const auto& b) {
                return a.second > b.second;
            });

            size_t available_slots = (distribution_escaped == 0) ? slots : slots - 1;

            // Binary search for the optimal number of symbols to escape
            auto left = 0;
            auto right = std::min<size_t>(available_slots, top_counts.size());

            while (left < right) {
                auto mid = left + (right - left) / 2;;
                assert(mid < top_counts.size() && mid <= available_slots);

                Distribution<symbol_t> mid_distribution;
                for (size_t i = 0; i < mid; i++) {
                    mid_distribution.set(top_counts[i].first, top_counts[i].second);
                }
                size_t mid_escaped = distribution_escaped;
                for (size_t i = mid; i < top_counts.size(); i++) {
                    mid_escaped += top_counts[i].second;
                }
                mid_distribution.set_escaped(mid_escaped);

                Distribution<symbol_t> mid1_approximation;
                CHECK_CALL(approximate(mid_distribution, mid1_approximation));
                double mid1_cost = mid_distribution.cross_entropy(mid1_approximation) * symbol_count + mid_escaped * escape_cost;

                mid_distribution.set(top_counts[mid].first, top_counts[mid].second);
                mid_escaped -= top_counts[mid].second;
                mid_distribution.set_escaped(mid_escaped);

                Distribution<symbol_t> mid2_approximation;
                CHECK_CALL(approximate(mid_distribution, mid2_approximation));
                double mid2_cost = mid_distribution.cross_entropy(mid2_approximation) * symbol_count + mid_escaped * escape_cost;

                if (mid1_cost < mid2_cost) {
                    right = mid;
                } else {
                    left = mid + 1;
                }
            }
            assert(left == right);

            // Apply the best found escaping
            Distribution<symbol_t> final_distribution;
            for (size_t i = 0; i < left; i++) {
                final_distribution.set(top_counts[i].first, top_counts[i].second);
            }
            size_t final_escaped = distribution_escaped;
            for (size_t i = left; i < top_counts.size(); i++) {
                final_escaped += top_counts[i].second;
            }
            final_distribution.set_escaped(final_escaped);
            CHECK_CALL(approximate(final_distribution, approximation));

            return 0;
        }

    public:
        // TODO: compress during merge phase
        template<typename in_iterator_t, typename = std::enable_if_t<
            std::is_same_v<typename std::iterator_traits<in_iterator_t>::value_type, symbol_t>>>
        CodingTableBuilder(in_iterator_t first, in_iterator_t last) {
            BlockedArray<symbol_t, 1 << 20> data(last - first);

            constexpr size_t chunks = 32;
            std::vector<size_t> block_borders(chunks + 1);
            size_t data_base = data.block_count() / chunks;
            size_t data_rem  = data.block_count() % chunks;

            block_borders[0] = 0;
            for (int i = 0; i < chunks; ++i) {
                block_borders[i + 1] = block_borders[i] + data_base + (i < data_rem ? 1 : 0);
            }
            assert(block_borders[chunks] == data.block_count());

            {
                TimingContext timing("Sorting data");
                parallel_inplace_sort(first, last, data.begin());
            }

            std::array<std::vector<std::pair<symbol_t, size_t>>, chunks> chunk_counts;
            std::vector<size_t> chunk_counts_sum(chunks, 0);
            std::vector<std::vector<symbol_t>> chunk_unique_samples(chunks);  
            std::vector<size_t> chunk_escaped(chunks, 0);
            {
                TimingContext timing("Counting distribution");              
                std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator((int)chunks),
                    [&](int chunk_id) {
                        size_t start_block = block_borders[chunk_id];
                        size_t end_block = block_borders[chunk_id + 1];

                        chunk_unique_samples[chunk_id].reserve(slots);

                        symbol_t current_symbol;
                        size_t current_count = 0;
                        for (size_t block_idx = start_block; block_idx < end_block; block_idx++) {
                            symbol_t* block_it = data.block(block_idx);
                            symbol_t* block_end = block_it + data.block_size(block_idx);

                            while (block_it != block_end) {
                                if (current_count == 0) {
                                    current_symbol = *block_it;
                                    current_count = 1;
                                } else if (*block_it == current_symbol) {
                                    current_count++;
                                } else {
                                    assert(*block_it != current_symbol && current_count > 0);
                                    if (is_infeasible(current_symbol) || (current_count == 1 && chunk_unique_samples[chunk_id].size() >= slots)) chunk_escaped[chunk_id] += current_count;
                                    else if (current_count == 1) chunk_unique_samples[chunk_id].push_back(current_symbol);
                                    else {
                                        chunk_counts[chunk_id].emplace_back(current_symbol, current_count);
                                        chunk_counts_sum[chunk_id] += current_count;
                                    }

                                    current_symbol = *block_it;
                                    current_count = 1;
                                }
                                block_it++;
                            }
                            data.erase_block(block_idx);
                        }
                        if (current_count == 0) return;
                        else if (is_infeasible(current_symbol)) chunk_escaped[chunk_id] += current_count;
                        else {
                            chunk_counts[chunk_id].emplace_back(current_symbol, current_count);
                            chunk_counts_sum[chunk_id] += current_count;
                        }
                    }
                );
            }

            {
                TimingContext timing("Merging counts");
                unique_samples.reserve(slots);
                for (int chunk_id = 0; chunk_id < chunks; chunk_id++) {
                    escaped += chunk_escaped[chunk_id];
                    counts_sum += chunk_counts_sum[chunk_id];

                    if (counts.size() > 0 && chunk_counts[chunk_id].size() > 0 && counts.back().first == chunk_counts[chunk_id].front().first) {
                        counts.back().second += chunk_counts[chunk_id].front().second;
                        counts.insert(counts.end(), chunk_counts[chunk_id].begin() + 1, chunk_counts[chunk_id].end());
                    } else {
                        if (counts.size() > 0 && counts.back().second == 1) {
                            if (unique_samples.size() < slots) unique_samples.push_back(counts.back().first);
                            else escaped += 1;

                            counts_sum -= 1;
                            counts.pop_back();
                        }
                        counts.insert(counts.end(), chunk_counts[chunk_id].begin(), chunk_counts[chunk_id].end());
                    }
                    chunk_counts[chunk_id].clear();

                    while (unique_samples.size() < slots && !chunk_unique_samples[chunk_id].empty()) {
                        unique_samples.push_back(chunk_unique_samples[chunk_id].back());
                        chunk_unique_samples[chunk_id].pop_back();
                    }
                    escaped += chunk_unique_samples[chunk_id].size();
                    chunk_unique_samples[chunk_id].clear();
                }
                if (counts.size() > 0 && counts.back().second == 1) {
                    if (unique_samples.size() < slots) unique_samples.push_back(counts.back().first);
                    else escaped += 1;

                    counts_sum -= 1;
                    counts.pop_back();
                }
                assert(last - first == counts_sum + escaped + unique_samples.size());
            }
        };

        int build_encoding_table(EncodingTable<symbol_t> *&encoding_table, double escape_cost) const {
            Distribution<symbol_t> approximation;
            CHECK_CALL(compute_coding_table_distribution(approximation, escape_cost));
            encoding_table = new EncodingTable(approximation);
            return 0;
        }
};

#endif // CODING_TABLE_BUILDER_HPP