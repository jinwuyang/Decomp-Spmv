#ifndef PRIORITY_QUEUE_HPP
#define PRIORITY_QUEUE_HPP

#include <vector>
#include <limits>
#include <iostream>
#include <cassert>

#include <tuple>

#include <map>

template <typename key_t, typename weight_t>
class priority_queue {
public:
    bool empty() const {
        return heap.empty();
    }

    void top(key_t &key, weight_t &prio) {
        assert(!heap.empty());
        key = heap[0];
        prio = this->prio[key];
    }

    void update(const key_t &key, const weight_t &new_prio) {
        if (!pos.contains(key)) push(key, new_prio);
        else if (new_prio < prio[key]) decrease_key(key, new_prio);
        else if (new_prio > prio[key]) increase_key(key, new_prio);
    }

    size_t size() const {
        return heap.size();
    }

private:
    std::vector<key_t> heap;
    std::vector<key_t> keys;
    std::map<key_t, int> pos;
    std::map<key_t, weight_t> prio;

    bool larger(const int &index_a, const int &index_b) const {
        return prio.at(heap.at(index_a)) > prio.at(heap.at(index_b)) || (prio.at(heap.at(index_a)) == prio.at(heap.at(index_b)) && heap.at(index_a) > heap.at(index_b));
    }

    void sift_up(int index) {
        while (index > 0) {
            int parent = (index - 1) / 2;
            if (larger(index, parent)) {
                swap(index, parent);
                index = parent;
            } else break;
        }
    }

    void sift_down(int index) {
        int size = heap.size();
        while (true) {
            int left = 2 * index + 1, right = 2 * index + 2;
            int largest = index;

            if (left < size && larger(left, largest))
                largest = left;
            if (right < size && larger(right, largest))
                largest = right;

            if (largest != index) {
                swap(index, largest);
                index = largest;
            } else break;
        }
    }

    void push(const key_t &key, const weight_t &prio) {
        assert(!pos.contains(key));
        this->prio[key] = prio;
        pos[key] = heap.size();
        heap.push_back(key);
        keys.push_back(key);
        sift_up(heap.size() - 1);
    }

    void decrease_key(const key_t &key, const weight_t &new_prio) {
        assert(pos.contains(key) && prio[key] > new_prio);
        prio[key] = new_prio;
        sift_down(pos[key]);
    }

    void increase_key(const key_t &key, const weight_t &new_prio) {
        assert(pos.contains(key) && prio[key] < new_prio);
        prio[key] = new_prio;
        sift_up(pos[key]);
    }
    
    void swap(int index_a, int index_b) {
        std::swap(heap[index_a], heap[index_b]);
        pos[heap[index_a]] = index_a;
        pos[heap[index_b]] = index_b;
    }
};

#endif // PRIORITY_QUEUE_HPP