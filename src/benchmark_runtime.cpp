#include "benchmark_runtime.hpp"

#include <algorithm>
#include <cstdlib>

namespace {
thread_local bool g_cutoff_enabled = false;
thread_local double g_cutoff_seconds = 0.0;
thread_local bool g_first_run_cutoff_enabled = false;
thread_local double g_first_run_cutoff_seconds = 0.0;
thread_local double g_cold_start_seconds = -1.0;

size_t env_size_t(
    const char* const name,
    const size_t fallback,
    const size_t min_value,
    const size_t max_value
) {
    const char* const value = std::getenv(name);
    if (!value || value[0] == '\0') return fallback;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (end == value) return fallback;
    return std::min(max_value, std::max(min_value, (size_t)parsed));
}
}

void benchmark_runtime_set_cutoff_seconds(const double seconds) {
    g_cutoff_enabled = seconds > 0.0;
    g_cutoff_seconds = seconds;
}

void benchmark_runtime_clear_cutoff() {
    g_cutoff_enabled = false;
    g_cutoff_seconds = 0.0;
}

bool benchmark_runtime_has_cutoff() {
    return g_cutoff_enabled;
}

double benchmark_runtime_cutoff_seconds() {
    return g_cutoff_seconds;
}

bool benchmark_runtime_exceeded_cutoff(const double elapsed_seconds) {
    return g_cutoff_enabled && elapsed_seconds > g_cutoff_seconds;
}

void benchmark_runtime_set_first_run_cutoff_seconds(const double seconds) {
    g_first_run_cutoff_enabled = seconds > 0.0;
    g_first_run_cutoff_seconds = seconds;
}

void benchmark_runtime_clear_first_run_cutoff() {
    g_first_run_cutoff_enabled = false;
    g_first_run_cutoff_seconds = 0.0;
}

bool benchmark_runtime_has_first_run_cutoff() {
    return g_first_run_cutoff_enabled;
}

double benchmark_runtime_first_run_cutoff_seconds() {
    return g_first_run_cutoff_seconds;
}

size_t benchmark_runtime_min_cutoff_runs() {
    return env_size_t("CSR_DTANS_BEST_MIN_CUTOFF_RUNS", 2, 1, 1024);
}

bool benchmark_runtime_exceeded_cutoff_after_run(
    const double elapsed_seconds,
    const size_t completed_runs
) {
    const size_t min_cutoff_runs = benchmark_runtime_min_cutoff_runs();
    if (completed_runs < min_cutoff_runs) return false;
    if (g_first_run_cutoff_enabled
        && completed_runs > 0
        && (elapsed_seconds / (double)completed_runs) > g_first_run_cutoff_seconds) {
        return true;
    }
    return benchmark_runtime_exceeded_cutoff(elapsed_seconds);
}

double benchmark_runtime_estimated_full_seconds(
    const double elapsed_seconds,
    const size_t completed_runs,
    const size_t measured_runs
) {
    if (completed_runs == 0 || completed_runs >= measured_runs) return elapsed_seconds;
    return elapsed_seconds * (double)measured_runs / (double)completed_runs;
}

void benchmark_runtime_set_cold_start_seconds(const double seconds) {
    g_cold_start_seconds = seconds;
}

void benchmark_runtime_clear_cold_start_seconds() {
    g_cold_start_seconds = -1.0;
}

double benchmark_runtime_cold_start_seconds() {
    return g_cold_start_seconds;
}
