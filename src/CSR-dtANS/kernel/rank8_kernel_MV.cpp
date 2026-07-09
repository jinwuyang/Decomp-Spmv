#include <iostream>
#include <string>

#include "CSR-dtANS/kernel/rank8_kernel_MV.hpp"

#include "benchmark_runtime.hpp"
#include "check.hpp"
#include "timing_context.hpp"

int rank8_spmat_vec_mul_kernel_benchmark(
    const rank8_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    value_t* d_scratch_res,
    const size_t runs,
    double& kernel_time_seconds,
    word_t block_threads
) {
    const size_t measured_runs = 1 + runs;

    rank8_kernel_launch_config_t launch_config;
    CHECK_CALL(rank8_spmat_vec_mul_kernel_prepare(spmat, launch_config, block_threads));

    const std::string rows_per_thread_label = spmat.rows_per_thread == 1
        ? std::string()
        : " R" + std::to_string(spmat.rows_per_thread);
    TimingContext timing("Launching 1 cold-start run + "
        + std::to_string(measured_runs) + " measured rank" + std::to_string(spmat.pair_bits)
        + rows_per_thread_label + " runs");

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));
    rank8_spmat_vec_mul_kernel_call(spmat, d_vec, d_res, launch_config);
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
        rank8_spmat_vec_mul_kernel_call(spmat, d_vec, d_scratch_res, launch_config);
        CHECK_CUDA(cudaPeekAtLastError());
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float run_elapsed_ms;
        CHECK_CUDA(cudaEventElapsedTime(&run_elapsed_ms, start, stop));
        elapsed_ms += run_elapsed_ms;
        completed_runs++;
        if (benchmark_runtime_exceeded_cutoff_after_run(elapsed_ms / 1000.0, completed_runs)) {
            std::cerr << "Early stopping rank" << spmat.pair_bits;
            if (spmat.rows_per_thread != 1) std::cerr << " R" << spmat.rows_per_thread;
            std::cerr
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
              << " rank" << spmat.pair_bits;
    if (spmat.rows_per_thread != 1) std::cerr << " R" << spmat.rows_per_thread;
    std::cerr << " decomp+spmv runs: "
              << kernel_time_seconds << " seconds, average "
              << measured_elapsed_seconds / average_runs
              << " seconds, cold-start "
              << benchmark_runtime_cold_start_seconds() << " seconds." << std::endl;

    return 0;
}
