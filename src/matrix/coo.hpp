#ifndef COO_HPP
#define COO_HPP

#include "configuration.h"

class coo_entry_t {
public:
    index_t row;
    index_t col;
    value_t val;
    coo_entry_t(const index_t row, const index_t col, const value_t val) : row(row), col(col), val(val) {}

    bool operator <(const coo_entry_t& other) const {
        return row < other.row || (row == other.row && col < other.col);
    }
};


#endif // COO_HPP