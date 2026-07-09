#ifndef BENCHMARK_RUNTIME_HPP
#define BENCHMARK_RUNTIME_HPP

#include <cstddef>

void benchmark_runtime_set_cutoff_seconds(double seconds);
void benchmark_runtime_clear_cutoff();
bool benchmark_runtime_has_cutoff();
double benchmark_runtime_cutoff_seconds();
bool benchmark_runtime_exceeded_cutoff(double elapsed_seconds);
void benchmark_runtime_set_first_run_cutoff_seconds(double seconds);
void benchmark_runtime_clear_first_run_cutoff();
bool benchmark_runtime_has_first_run_cutoff();
double benchmark_runtime_first_run_cutoff_seconds();
size_t benchmark_runtime_min_cutoff_runs();
bool benchmark_runtime_exceeded_cutoff_after_run(double elapsed_seconds, size_t completed_runs);
double benchmark_runtime_estimated_full_seconds(double elapsed_seconds, size_t completed_runs, size_t measured_runs);
void benchmark_runtime_set_cold_start_seconds(double seconds);
void benchmark_runtime_clear_cold_start_seconds();
double benchmark_runtime_cold_start_seconds();

#endif
