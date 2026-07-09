#ifndef DISTRIBUTION_HPP
#define DISTRIBUTION_HPP

#include <queue>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <execution>
#include <random>
#include <boost/unordered_map.hpp>

#include <iostream>
#include <fstream>

template<typename scalar_t>
class Distribution;

#include "check.hpp"
#include "data_structures/priority_queue.hpp"
#include "data_structures/coding_table_builder.hpp"

template<typename scalar_t>
class Distribution {
    template <typename symbol_t, size_t slots, size_t max_slots_per_symbol, typename IsInfeasible>
    friend class CodingTableBuilder; // TODO: friend only "::approximate"

    private:
        boost::unordered_map<scalar_t, size_t> counter;
        size_t count;
        size_t escaped = 0;
        size_t unused;

        Distribution(size_t unused) : count(unused), unused(unused) {};

    public:
        bool empty() const {
            return count == 0;
        }

        void set(const scalar_t& scalar, size_t new_count) {
            size_t current_count = (*this)[scalar];
            count += new_count - current_count;
            if (new_count) counter[scalar] = new_count;
            else counter.erase(scalar);
        }

        void set_escaped(size_t new_count) {
            count += new_count - escaped;
            escaped = new_count;
        }

        size_t get_escaped() const {
            return escaped;
        }

        void save(const std::string& filename) const { // TODO: Remove or polish
            std::ofstream outfile(filename);
            if (!outfile.is_open()) {
            throw std::runtime_error("Could not open file for writing");
            }
            outfile << "{" << std::endl;
            for (const auto& [scalar, scalar_count] : counter) {
                outfile << scalar << " : " << scalar_count << "," << std::endl;
            }
            outfile << "}" << std::endl;
            outfile.close();
        }
       
        Distribution() : count(0), unused(0) {};

        template<typename in_iterator_t, typename = std::enable_if_t<
            std::is_same_v<typename std::iterator_traits<in_iterator_t>::value_type, scalar_t>>>
        void insert(in_iterator_t first, in_iterator_t last) {
            for (auto it = first; it < last; it++) {
                set(*it, (*this)[*it] + 1);
            }
        }

        size_t size() const {
            return count;
        }

        size_t distinct() const {
            return counter.size() + ((escaped > 0) ? 1 : 0);
        }

        // TODO: this is fast enough for now. However, ideally distribution would be a tree where we store the probabilty of the left and right subtree (hence drawing would be O(log n))
        scalar_t draw(std::mt19937& gen) const {
            if (count == 0) {
                throw std::invalid_argument("Cannot draw from empty Distribution");
            }

            std::uniform_int_distribution<size_t> dis(0, count - 1);
            size_t draw = dis(gen);
            for (const auto& [scalar, scalar_count] : counter) {
                if (draw < scalar_count) return scalar;
                draw -= scalar_count;
            }

            if (draw < escaped) assert(false && "TODO: Handle escaped scalars");
            draw -= escaped;
            assert(draw < unused);
            assert(false && "TODO: Handle unused scalars");
        }

        int scrub(const scalar_t scalar_treshold, size_t& budget, double min_size_reduction_per_row, size_t balls, size_t max_balls) {
            std::vector<std::pair<scalar_t, size_t>> counts; counts.reserve(counter.size());

            for (const auto& [scalar, scalar_count] : counter) {
                if (scalar > scalar_treshold) {
                    count -= scalar_count;
                    if (scalar_count > budget) return 1;
                    budget -= scalar_count;
                } else {
                    counts.push_back({scalar, scalar_count});
                }
            }

            counter.clear(); counter.reserve(counts.size());
            for (const auto& [scalar, scalar_count] : counts) {
                counter[std::move(scalar)] = std::move(scalar_count);
            }

            assert(counts.size() == counter.size());
            std::sort(std::execution::par_unseq, counts.begin(), counts.end(), [](const auto& a, const auto& b) {
                return a.second < b.second;
            });

            auto it = counts.cbegin();
            while (distinct() > balls) {
                assert(it < counts.cend());
                assert(budget >= it->second);
                set(it->first, 0);
                if (it->second > budget) return 1;
                budget -= it->second;
                it++;
            }

            Distribution old_approximation;
            CHECK_CALL(approximate(old_approximation, balls, max_balls));
            double old_entropy = cross_entropy(old_approximation);
            while (it < counts.cend() && budget >= it->second) {
                set(it->first, 0);
                Distribution new_approximation;
                CHECK_CALL(approximate(new_approximation, balls, max_balls));
                double new_entropy = cross_entropy(new_approximation);
                double size_reduction_per_row = (old_entropy - new_entropy) * (count - budget) / it->second;

                if (size_reduction_per_row >= min_size_reduction_per_row) {
                    old_entropy = new_entropy;
                    budget -= it->second;
                    it++;
                } else {
                    set(it->first, it->second);
                    break;
                }
            }

            return 0;
        }

        size_t operator[](const scalar_t& scalar) const {
            auto it = counter.find(scalar);
            return it != counter.end() ? it->second : 0;
        }

        const auto begin() const {
            return counter.cbegin();
        }

        const auto end() const {
            return counter.cend();
        }

        const auto find(const scalar_t& scalar) const {
            return counter.find(scalar);
        }

        double cross_entropy(const Distribution& other) const {
            if (count == 0) return 0.0;

            double result = 0;
            if (escaped > 0) {
                if (other.escaped == 0) throw std::invalid_argument("If this Distribution has escaped scalars, other Distribution has to have them as well");
                result += escaped * log2(static_cast<double>(other.escaped));
            }

            for (const auto& [scalar, scalar_count] : counter) {
                if (other.counter.find(scalar) == other.counter.end()) throw std::invalid_argument("Scalars of this Distribution have to be in other Distribution");
                result += scalar_count * log2(static_cast<double>(other.counter.at(scalar)));
            }
            return -(result / (count - unused) - log2(other.count));
        }

        double entropy() const {
            return cross_entropy(*this);
        }
};

#endif // DISTRIBUTION_HPP