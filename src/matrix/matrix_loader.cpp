#include "matrix/matrix_loader.hpp"

#include "matrix/matrix_market.hpp"
#include "random_graphs/erdos_renyi.hpp"
#include "random_graphs/watts_strogatz.hpp"
#include "random_graphs/barabasi_albert.hpp"
#include "random_graphs/klemm_eguiluz.hpp"
#include <cassert>
#include "matrix/matrix_helpers.hpp"

int load_matrix(const std::string descriptor, fast_matrix_market::matrix_market_header& header, std::vector<index_t>& coo_row_ind, std::vector<index_t>& coo_col_ind, std::vector<value_t>& coo_val, std::vector<index_t>& row_lengths, std::vector<size_t>& csr_row_ptr, size_t& num_nonzeros) {
    size_t head_comma = -1;
    size_t tail_comma = descriptor.find(',', head_comma + 1);
    if (tail_comma == std::string::npos) return 1;

    std::string type = descriptor.substr(head_comma + 1, tail_comma);
    head_comma = tail_comma;
    if (type == "MM") {
        tail_comma = descriptor.length();
        std::string filename = descriptor.substr(head_comma + 1, tail_comma);
        head_comma = tail_comma;

        read_matrix_market(filename.c_str(), header, coo_row_ind, coo_col_ind, coo_val, row_lengths, csr_row_ptr, num_nonzeros);
    } else if (type == "ER") {
        tail_comma = descriptor.find(',', head_comma + 1);
        if (tail_comma == std::string::npos) return 1;
        index_t n = std::stoi(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;
        
        tail_comma = descriptor.find(',', head_comma + 1);
        if (tail_comma == std::string::npos) return 1;
        double p = std::stod(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;
        
        tail_comma = descriptor.length();
        if (tail_comma == std::string::npos) return 1;
        value_t value = std::stof(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;

        header.nrows = n;
        header.ncols = n;
        generate_erdos_renyi_graph(header, coo_row_ind, coo_col_ind, coo_val, p, value);
        num_nonzeros = header.nnz;
        compress_row_indices(header, coo_row_ind, row_lengths, csr_row_ptr);
    } else if (type == "WS") {
        tail_comma = descriptor.find(',', head_comma + 1);
        if (tail_comma == std::string::npos) return 1;
        index_t n = std::stoi(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;
        
        tail_comma = descriptor.find(',', head_comma + 1);
        if (tail_comma == std::string::npos) return 1;
        index_t K = std::stoi(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;
        
        tail_comma = descriptor.find(',', head_comma + 1);
        if (tail_comma == std::string::npos) return 1;
        double beta = std::stod(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;
        
        tail_comma = descriptor.length();
        if (tail_comma == std::string::npos) return 1;
        value_t value = std::stof(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;

        header.nrows = n;
        header.ncols = n;
        generate_watts_strogatz_graph(header, coo_row_ind, coo_col_ind, coo_val, K, beta, value);
        num_nonzeros = header.nnz;
        compress_row_indices(header, coo_row_ind, row_lengths, csr_row_ptr);
    } else if (type == "BA") {
        tail_comma = descriptor.find(',', head_comma + 1);
        if (tail_comma == std::string::npos) return 1;
        index_t n = std::stoi(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;
    
        tail_comma = descriptor.find(',', head_comma + 1);
        if (tail_comma == std::string::npos) return 1;
        index_t m0 = std::stoi(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;
        
        tail_comma = descriptor.find(',', head_comma + 1);
        if (tail_comma == std::string::npos) return 1;
        index_t m = std::stoi(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;
        
        tail_comma = descriptor.length();
        if (tail_comma == std::string::npos) return 1;
        value_t value = std::stof(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;

        header.nrows = n;
        header.ncols = n;
        generate_barabasi_albert_graph(header, coo_row_ind, coo_col_ind, coo_val, m0, m, value);
        num_nonzeros = header.nnz;
        compress_row_indices(header, coo_row_ind, row_lengths, csr_row_ptr);
    } else if (type == "KE") {
        tail_comma = descriptor.find(',', head_comma + 1);
        if (tail_comma == std::string::npos) return 1;
        index_t n = std::stoi(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;
        
        tail_comma = descriptor.find(',', head_comma + 1);
        if (tail_comma == std::string::npos) return 1;
        index_t m = std::stoi(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;

        tail_comma = descriptor.find(',', head_comma + 1);
        if (tail_comma == std::string::npos) return 1;
        double a = std::stod(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;
        
        tail_comma = descriptor.length();
        if (tail_comma == std::string::npos) return 1;
        value_t value = std::stof(descriptor.substr(head_comma + 1, tail_comma));
        head_comma = tail_comma;

        header.nrows = n;
        header.ncols = n;
        generate_klemm_eguiluz_graph(header, coo_row_ind, coo_col_ind, coo_val, m, a, value);
        num_nonzeros = header.nnz;
        compress_row_indices(header, coo_row_ind, row_lengths, csr_row_ptr);
    } else {
        return 1;
    }

    assert(head_comma == tail_comma);
    assert(tail_comma == descriptor.length());
    return 0;
}
