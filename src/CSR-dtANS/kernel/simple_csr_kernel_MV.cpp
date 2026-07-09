#include <iostream>

#include "CSR-dtANS/kernel/simple_csr_kernel_MV.hpp"

#include "benchmark_runtime.hpp"
#include "check.hpp"
#include "return_codes.h"
#include "timing_context.hpp"

int simple_csr_row_spmat_vec_mul_kernel_benchmark(
    const simple_csr_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    value_t* d_scratch_res,
    const size_t runs,
    double& kernel_time_seconds,
    word_t block_threads
) {
    const size_t measured_runs = 1 + runs;

    TimingContext timing("Launching 1 cold-start run + " + std::to_string(measured_runs)
        + " measured simple CSR row runs");

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));
    simple_csr_row_spmat_vec_mul_kernel_call(spmat, d_vec, d_res, block_threads);
    CHECK_CUDA(cudaPeekAtLastError());
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float cold_start_ms;
    CHECK_CUDA(cudaEventElapsedTime(&cold_start_ms, start, stop));
    benchmark_runtime_set_cold_start_seconds(cold_start_ms / 1000.0);

    float elapsed_ms = 0.0f;
    size_t completed_runs = 0;
    for (size_t i = 0; i < measured_runs; i++) {
        CHECK_CUDA(cudaEventRecord(start));
        simple_csr_row_spmat_vec_mul_kernel_call(spmat, d_vec, d_scratch_res, block_threads);
        CHECK_CUDA(cudaPeekAtLastError());
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float run_elapsed_ms;
        CHECK_CUDA(cudaEventElapsedTime(&run_elapsed_ms, start, stop));
        elapsed_ms += run_elapsed_ms;
        completed_runs++;
        if (benchmark_runtime_exceeded_cutoff_after_run(elapsed_ms / 1000.0, completed_runs)) {
            std::cerr << "Early stopping simple CSR row after "
                      << completed_runs << "/" << measured_runs
                      << " measured runs; elapsed " << elapsed_ms / 1000.0
                      << " seconds exceeded cutoff "
                      << benchmark_runtime_cutoff_seconds() << " seconds." << std::endl;
            break;
        }
    }

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    const double measured_elapsed_seconds = elapsed_ms / 1000.0;
    kernel_time_seconds = benchmark_runtime_estimated_full_seconds(measured_elapsed_seconds, completed_runs, measured_runs);
    const size_t average_runs = completed_runs == 0 ? 1 : completed_runs;
    std::cerr << "Kernel time for " << completed_runs << "/" << measured_runs
              << " simple CSR row runs: " << kernel_time_seconds
              << " seconds, average " << measured_elapsed_seconds / average_runs
              << " seconds, cold-start "
              << benchmark_runtime_cold_start_seconds()
              << " seconds." << std::endl;

    return RETURN_SUCCESS;
}

int simple_csr_fixed_spmat_vec_mul_kernel_benchmark(
    const simple_csr_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    value_t* d_scratch_res,
    const size_t runs,
    double& kernel_time_seconds,
    index_t elements_per_thread,
    word_t block_threads
) {
    const size_t measured_runs = 1 + runs;

    TimingContext timing("Launching 1 cold-start run + " + std::to_string(measured_runs)
        + " measured simple CSR fixed" + std::to_string(elements_per_thread) + " runs");

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaMemset(d_res, 0, spmat.nrows * sizeof(value_t)));
    CHECK_CUDA(cudaEventRecord(start));
    simple_csr_fixed_spmat_vec_mul_kernel_call(spmat, d_vec, d_res, elements_per_thread, block_threads);
    CHECK_CUDA(cudaPeekAtLastError());
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float cold_start_ms;
    CHECK_CUDA(cudaEventElapsedTime(&cold_start_ms, start, stop));
    benchmark_runtime_set_cold_start_seconds(cold_start_ms / 1000.0);

    float elapsed_ms = 0.0f;
    size_t completed_runs = 0;
    for (size_t i = 0; i < measured_runs; i++) {
        CHECK_CUDA(cudaMemset(d_scratch_res, 0, spmat.nrows * sizeof(value_t)));
        CHECK_CUDA(cudaEventRecord(start));
        simple_csr_fixed_spmat_vec_mul_kernel_call(spmat, d_vec, d_scratch_res, elements_per_thread, block_threads);
        CHECK_CUDA(cudaPeekAtLastError());
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float run_elapsed_ms;
        CHECK_CUDA(cudaEventElapsedTime(&run_elapsed_ms, start, stop));
        elapsed_ms += run_elapsed_ms;
        completed_runs++;
        if (benchmark_runtime_exceeded_cutoff_after_run(elapsed_ms / 1000.0, completed_runs)) {
            std::cerr << "Early stopping simple CSR fixed" << elements_per_thread
                      << " after " << completed_runs << "/" << measured_runs
                      << " measured runs; elapsed " << elapsed_ms / 1000.0
                      << " seconds exceeded cutoff "
                      << benchmark_runtime_cutoff_seconds() << " seconds." << std::endl;
            break;
        }
    }

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    const double measured_elapsed_seconds = elapsed_ms / 1000.0;
    kernel_time_seconds = benchmark_runtime_estimated_full_seconds(measured_elapsed_seconds, completed_runs, measured_runs);
    const size_t average_runs = completed_runs == 0 ? 1 : completed_runs;
    std::cerr << "Kernel time for " << completed_runs << "/" << measured_runs
              << " simple CSR fixed" << elements_per_thread << " runs: "
              << kernel_time_seconds << " seconds, average "
              << measured_elapsed_seconds / average_runs
              << " seconds, cold-start "
              << benchmark_runtime_cold_start_seconds() << " seconds." << std::endl;

    return RETURN_SUCCESS;
}
