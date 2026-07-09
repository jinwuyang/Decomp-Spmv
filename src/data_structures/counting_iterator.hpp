#include <iterator>

#ifndef COUNTING_ITERATOR_HPP
#define COUNTING_ITERATOR_HPP

class counting_iterator {
    int count;
public:
    using iterator_category = std::random_access_iterator_tag;
    using difference_type   = std::ptrdiff_t;
    using value_type        = int;
    using pointer           = int*;
    using reference         = int&;

    counting_iterator(int v = 0) : count(v) {}

    int operator*() const { return count; }

    counting_iterator& operator++() { ++count; return *this; }
    counting_iterator operator++(int) { counting_iterator tmp = *this; ++count; return tmp; }
    counting_iterator& operator--() { --count; return *this; }
    counting_iterator operator--(int) { counting_iterator tmp = *this; --count; return tmp; }

    counting_iterator& operator+=(difference_type n) { count += n; return *this; }
    counting_iterator& operator-=(difference_type n) { count -= n; return *this; }

    int operator[](difference_type n) const { return count + n; }

    friend counting_iterator operator+(counting_iterator it, difference_type n) { return counting_iterator(it.count + n); }
    friend counting_iterator operator+(difference_type n, counting_iterator it) { return counting_iterator(it.count + n); }
    friend counting_iterator operator-(counting_iterator it, difference_type n) { return counting_iterator(it.count - n); }
    friend difference_type operator-(counting_iterator a, counting_iterator b) { return a.count - b.count; }

    friend bool operator==(counting_iterator a, counting_iterator b) { return a.count == b.count; }
    friend bool operator!=(counting_iterator a, counting_iterator b) { return a.count != b.count; }
    friend bool operator<(counting_iterator a, counting_iterator b) { return a.count < b.count; }
    friend bool operator>(counting_iterator a, counting_iterator b) { return a.count > b.count; }
    friend bool operator<=(counting_iterator a, counting_iterator b) { return a.count <= b.count; }
    friend bool operator>=(counting_iterator a, counting_iterator b) { return a.count >= b.count; }
};

#endif // COUNTING_ITERATOR_HPP
