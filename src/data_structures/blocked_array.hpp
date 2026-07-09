#include <cstddef>
#include <vector>
#include <memory>
#include <iterator>
#include <cassert>
#include <sys/mman.h>

#ifndef BLOCKED_ARRAY_HPP
#define BLOCKED_ARRAY_HPP

template <typename T, std::size_t B=0x100000>
class BlockedArray {
public:
    using value_type = T;
    using size_type = std::size_t;

private:
    size_type n; // total elements
    T* data; // each block has B elements

public:
    explicit BlockedArray(size_type n) : n(n)  {
        if (n == 0) {
            data = nullptr;
        } else {
            data = static_cast<T*>(mmap(nullptr, n * sizeof(T),
                                PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
            if (data == MAP_FAILED) throw std::bad_alloc();
        }
    }

    BlockedArray(const BlockedArray&) = delete;
    BlockedArray& operator=(const BlockedArray&) = delete;

    BlockedArray(BlockedArray&& other) noexcept
        : n(other.n), data(other.data) {
        other.data = nullptr;
        other.n = 0;
    }

    BlockedArray& operator=(BlockedArray&& other) noexcept {
        if (this != &other) {
            data = other.data;
            n = other.n;
            other.data = nullptr;
            other.n = 0;
        }
        return *this;
    }

    ~BlockedArray() {
        // call destructors for initialized elements
        for (size_type i = 0; i < n; i++) {
            data[i].~T();
        }
        munmap(data, n * sizeof(T));
    }

    T& operator[](size_type idx) {
        assert(idx < n);
        return data[idx];
    }

    const T& operator[](size_type idx) const {
        assert(idx < n);
        return data[idx];
    }

    size_type size() const { return n; }

    size_type size_of_block() const { return B; }

    size_type block_count() const { return (n + B - 1) / B; }

    T* block(size_type block_idx) {
        assert(block_idx < block_count());
        return data + block_idx * B;
    }

    const T* block(size_type block_idx) const {
        assert(block_idx < block_count());
        return data + block_idx * B;
    }

    size_type block_size(size_type block_idx) const {
        assert(block_idx < block_count());
        return std::min(B, n - block_idx * B);
    }

    void erase_block(size_type block_idx) {
        assert(block_idx < block_count());
        for (size_type i = block_idx * B; i < std::min((block_idx + 1) * B, n); i++)
            data[i].~T(); // call destructors
        assert(madvise(data + block_idx * B, block_size(block_idx) * sizeof(T), MADV_DONTNEED) == 0);
    }

    class iterator {
        BlockedArray* arr;
        size_type pos;

    public:
        using iterator_category = std::random_access_iterator_tag;
        using value_type = T;
        using difference_type = std::ptrdiff_t;
        using pointer = T*;
        using reference = T&;

        iterator(BlockedArray* arr, size_type pos) : arr(arr), pos(pos) {}

        reference operator*() const { return (*arr)[pos]; }
        pointer operator->() const { return &(*arr)[pos]; }

        iterator& operator++() { ++pos; return *this; }
        iterator operator++(int) { iterator tmp = *this; ++*this; return tmp; }
        iterator& operator--() { --pos; return *this; }
        iterator operator--(int) { iterator tmp = *this; --*this; return tmp; }

        iterator operator+(difference_type d) const { return iterator(arr, pos + d); }
        iterator operator-(difference_type d) const { return iterator(arr, pos - d); }
        iterator& operator+=(difference_type d) { pos += d; return *this; }
        iterator& operator-=(difference_type d) { pos -= d; return *this; }
        difference_type operator-(const iterator& other) const { return pos - other.pos; }

        bool operator==(const iterator& other) const { return pos == other.pos; }
        bool operator!=(const iterator& other) const { return pos != other.pos; }
        bool operator<(const iterator& other) const { return pos < other.pos; }
        bool operator<=(const iterator& other) const { return pos <= other.pos; }
        bool operator>(const iterator& other) const { return pos > other.pos; }
        bool operator>=(const iterator& other) const { return pos >= other.pos; }
    };

    iterator begin() { return iterator(this, 0); }
    iterator end() { return iterator(this, n); }

    class const_iterator {
        const BlockedArray* arr;
        size_type pos;

    public:
        using iterator_category = std::random_access_iterator_tag;
        using value_type = T;
        using difference_type = std::ptrdiff_t;
        using pointer = const T*;
        using reference = const T&;

        const_iterator(const BlockedArray* arr, size_type pos) : arr(arr), pos(pos) {}

        reference operator*() const { return (*arr)[pos]; }
        pointer operator->() const { return &(*arr)[pos]; }

        const_iterator& operator++() { ++pos; return *this; }
        const_iterator operator++(int) { const_iterator tmp = *this; ++*this; return tmp; }
        const_iterator& operator--() { --pos; return *this; }
        const_iterator operator--(int) { const_iterator tmp = *this; --*this; return tmp; }

        const_iterator operator+(difference_type d) const { return const_iterator(arr, pos + d); }
        const_iterator operator-(difference_type d) const { return const_iterator(arr, pos - d); }
        const_iterator& operator+=(difference_type d) { pos += d; return *this; }
        const_iterator& operator-=(difference_type d) { pos -= d; return *this; }
        difference_type operator-(const const_iterator& other) const { return pos - other.pos; }

        bool operator==(const const_iterator& other) const { return pos == other.pos; }
        bool operator!=(const const_iterator& other) const { return pos != other.pos; }
        bool operator<(const const_iterator& other) const { return pos < other.pos; }
        bool operator<=(const const_iterator& other) const { return pos <= other.pos; }
        bool operator>(const const_iterator& other) const { return pos > other.pos; }
        bool operator>=(const const_iterator& other) const { return pos >= other.pos; }
    };

    const_iterator begin() const { return const_iterator(this, 0); }
    const_iterator end() const { return const_iterator(this, n); }
};

#endif // BLOCKED_ARRAY_HPP