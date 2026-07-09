#include <fstream>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "check.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <.mtx file>" << std::endl;
        return RETURN_ERROR;
    }

    fast_matrix_market::matrix_market_header header;
    fast_matrix_market::read_options options = { .generalize_symmetry = (bool)GENERALIZE_SYMMETRY };

    std::ifstream file(argv[1]);
    if (!file) {
        std::cerr << "Failed to open file: " << argv[1] << std::endl;
        return RETURN_ERROR;
    }

    fast_matrix_market::read_header(file, header);
    size_t num_nonzeros = fast_matrix_market::get_storage_nnz(header, options);

    std::cout << "nrows: " << header.nrows << std::endl;
    std::cout << "ncols: " << header.ncols << std::endl;
    std::cout << "nnz: " << num_nonzeros << std::endl;
    std::cout << "type: " << fast_matrix_market::field_map.at(header.field) << std::endl;

    return RETURN_SUCCESS;
}