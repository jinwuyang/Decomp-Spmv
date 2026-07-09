#! /usr/bin/env python3

RUNS = 7
CACHE = 96 * 1024 * 1024  # 96 MB
VRAM = 32607 << 20 # From nvidia-smi

import os
import ast
from statistics import median

from rich.progress import Progress, BarColumn, MofNCompleteColumn, TimeElapsedColumn, DownloadColumn, TransferSpeedColumn

from reproduce.Hashes import compute_hashes
from reproduce.SS import fetch_matrices
from reproduce.PersistentDict import MultilayerPersistentDict, PersistentDict
from reproduce.Tools import matrix_info, benchmark, make
from reproduce.Configuration import Configuration
from reproduce.Plots import relative_plot, size_plot
from reproduce.Tables import success_table
from reproduce.Data import relative

cusparse = { 
    "CSR": r'^void (?:cusparse::)?csrmv_v\d_kernel<.*>\(.*\)$',
    "COO": r'^void (?:cusparse::)?coomv_kernel<.*>\(.*\)$',
    "SELL": r'^void (?:cusparse::)?sellmv_v\d_(?:2D_)?kernel<.*>\(.*\)$'
}
csr_dtANS = {
    "CSR-dtANS": r'^dtANS_spmat_vec_mul_kernel\(.*\)$',
    "CSR-dtANS_RANK2": r'^rank2_spmat_vec_mul_kernel\(.*\)$',
    "CSR-dtANS_RANK4": r'^rank4_spmat_vec_mul_kernel\(.*\)$',
    "CSR-dtANS_RANK8": r'^rank8_spmat_vec_mul_kernel\(.*\)$',
    "CSR-dtANS_RANK16": r'^rank16_spmat_vec_mul_kernel\(.*\)$',
    "CSR-dtANS_RANK32": r'^rank32_spmat_vec_mul_kernel\(.*\)$'
}
algorithms = cusparse | csr_dtANS# | csr_dtANS_permuted
metrics = {"sm__cycles_elapsed.avg", "sm__cycles_elapsed.avg.per_second"}
configurations = {
    Configuration(precision=bits, generalize_symmetry=gen, cache=cache)
    for bits in ['32', '64']
    for gen in [True]
    for cache in ['warm', 'cold']
}
supported_types = ["real", "integer", "pattern"]

dir_data = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(dir_data, exist_ok=True)
dir_bin = os.path.join(os.path.dirname(__file__), "bin")
bin_ncu_path = "/usr/local/cuda/bin/ncu"

dir_plots = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(dir_plots, exist_ok=True)
dir_tables = os.path.join(os.path.dirname(__file__), "tables")
os.makedirs(dir_tables, exist_ok=True)

# Download all problems from the SuiteSparse Matrix Collection
dir_matrices = os.path.join(os.path.dirname(__file__), "matrices")
mtx_files = fetch_matrices(dir_matrices)

mtx_file_sizes = { mtx_file: os.path.getsize(mtx_file) for mtx_file in mtx_files }
mtx_files_size = sum(mtx_file_sizes.values())

print(f"Found {len(mtx_files)} .mtx files with total size {mtx_files_size / (1024**3):.2f} GiB")

hashes = compute_hashes(mtx_files)

hash_to_mtx_file = { hash : mtx_file for mtx_file, hash in hashes.items() }
hash_to_mtx_file_size = sum(os.path.getsize(f) for f in hash_to_mtx_file.values())
print(f"Found {len(hash_to_mtx_file)} unique .mtx files with total size {hash_to_mtx_file_size / (1024**3):.2f} GiB")

nnz_dict = MultilayerPersistentDict(os.path.join(dir_data, "nnz"), 1)

nrows_dict = PersistentDict(os.path.join(dir_data, "nrows"))

type_dict = PersistentDict(os.path.join(dir_data, "type"))

metrics_dict = MultilayerPersistentDict(os.path.join(dir_data, "metrics"), 3)

sizes_dict = MultilayerPersistentDict(os.path.join(dir_data, "sizes"), 2)

with Progress(
    "[progress.description]{task.description}",
    BarColumn(),
    MofNCompleteColumn(),
    TimeElapsedColumn()
) as progress_count, Progress(
        "[progress.description]{task.description}",
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        speed_estimate_period=float('inf')
    ) as progress_gb:
    configuration_task = progress_count.add_task("Running for all configurations", total=len(configurations))
    for configuration in configurations:
        precision_generality_cache_tag = configuration.get_precision_generality_cache_tag()
        precision_generality_tag = configuration.get_precision_generality_tag()
        generality_tag = configuration.get_generality_tag()

        compile_task = progress_count.add_task(f"Compiling {configuration}...", total=1)
        make(configuration)
        progress_count.update(compile_task, advance=1)
        progress_count.remove_task(compile_task)

        process_task_gb = progress_gb.add_task(" " * len(f"Processing {configuration}..."), total=mtx_files_size)
        process_task_count = progress_count.add_task(f"Processing {configuration}...", total=len(hash_to_mtx_file))
        for hash, mtx_file in sorted(hash_to_mtx_file.items()):
            if hash not in nnz_dict[generality_tag] or hash not in nrows_dict or hash not in type_dict:
                matrix_info_res = matrix_info(configuration, mtx_file)
                if hash not in nnz_dict[generality_tag]:
                    nnz_dict[generality_tag][hash] = matrix_info_res["nnz"]
                else:
                    assert(nnz_dict[generality_tag][hash] == matrix_info_res["nnz"])
                if hash not in nrows_dict:
                    nrows_dict[hash] = matrix_info_res["nrows"]
                else:
                    assert(nrows_dict[hash] == matrix_info_res["nrows"])
                if hash not in type_dict:
                    type_dict[hash] = matrix_info_res["type"]
                else:
                    assert(type_dict[hash] == matrix_info_res["type"])

            if type_dict[hash] not in supported_types:
                assert(type_dict[hash] in ["complex"]) # If this breaks, different types were added (check, if they are compatible with being converted to floating-point numbers)
                progress_count.update(process_task_count, advance=1)
                progress_gb.update(process_task_gb, advance=mtx_file_sizes[mtx_file])
                continue

            # This is not necessary minimal, but saves time as ncu has to only be called once (unless there is some error)
            missing_algorithms = {}
            for algorithm in algorithms:
                if hash not in sizes_dict[precision_generality_tag][algorithm]:
                    missing_algorithms |= { algorithm: algorithms[algorithm] }
                else:
                    for metric in metrics:
                        if hash not in metrics_dict[precision_generality_cache_tag][algorithm][metric]:
                            missing_algorithms |= { algorithm: algorithms[algorithm] }
                        elif metrics_dict[precision_generality_cache_tag][algorithm][metric][hash] is not None and len(metrics_dict[precision_generality_cache_tag][algorithm][metric][hash]) != RUNS:
                            raise RuntimeError(f"Expected {RUNS} runs for metric {metric} of algorithm {algorithm} on matrix with hash {hash}, but found {len(metrics_dict[precision_generality_cache_tag][algorithm][metric][hash])} runs. To fix this, delete existing data or change RUNS to old value.")

            if missing_algorithms:
                res = benchmark(bin_ncu_path, metrics, configuration, mtx_file, missing_algorithms, RUNS)
                assert(res.keys() == missing_algorithms.keys())
                for algorithm, algorithm_res in res.items():
                    assert(algorithm_res.keys() == {"Size", "Metrics"})
                    if algorithm_res["Size"] is None:
                        print(f"Warning: algorithm {algorithm} failed on matrix {mtx_file} (hash {hash})")
                    if hash in sizes_dict[precision_generality_tag][algorithm]:
                        assert(sizes_dict[precision_generality_tag][algorithm][hash] == algorithm_res["Size"])
                    else:
                        sizes_dict[precision_generality_tag][algorithm][hash] = algorithm_res["Size"]
                    for metric in metrics:
                        metrics_dict[precision_generality_cache_tag][algorithm][metric][hash] = None if algorithm_res["Metrics"] is None else algorithm_res["Metrics"][metric]
            progress_count.update(process_task_count, advance=1)
            progress_gb.update(process_task_gb, advance=mtx_file_sizes[mtx_file])
        progress_count.remove_task(process_task_count)
        progress_gb.remove_task(process_task_gb)
        progress_count.update(configuration_task, advance=1)

supported_matrices = [ hash for hash in hash_to_mtx_file if type_dict[hash] in supported_types ]
print(f"Of these, {len(supported_matrices)} are of supported types: {supported_types}.")

nnz_per_row = { generality_tag : { hash: nnz_dict[generality_tag][hash] / nrows_dict[hash] for hash in hash_to_mtx_file if hash in nnz_dict[generality_tag] and hash in nrows_dict } for generality_tag in nnz_dict.keys() }

runtime_dict = {
    precision_generality_cache_tag : {
        algorithm : {
            hash : median([ cycles / freq for cycles, freq in zip(algorithm_metrics["sm__cycles_elapsed.avg"][hash], algorithm_metrics["sm__cycles_elapsed.avg.per_second"][hash]) ])
                if (algorithm_metrics["sm__cycles_elapsed.avg"][hash] is not None and algorithm_metrics["sm__cycles_elapsed.avg.per_second"][hash] is not None)
                else None
            for hash in hash_to_mtx_file
            if hash in algorithm_metrics["sm__cycles_elapsed.avg"] and hash in algorithm_metrics["sm__cycles_elapsed.avg.per_second"]
        } for algorithm, algorithm_metrics in configuration_metrics.items()
    } for precision_generality_cache_tag, configuration_metrics in metrics_dict.items()
}

def runtime_and_size_of_fastest(runtimes, sizes, algorithms):
    fastest_runtimes = {}
    corresponding_sizes = {}
    hashes = set.union(*(set(runtimes[algorithm].keys()) for algorithm in algorithms))
    for hash in hashes:
        fastest_runtime = float('inf')
        corresponding_size = float('inf')
        for algorithm in algorithms:
            assert(hash in runtimes[algorithm])
            assert(hash in sizes[algorithm])
            runtime = runtimes[algorithm][hash] if runtimes[algorithm][hash] is not None else float('inf')
            size = sizes[algorithm][hash]
            assert(size is not None)
            if runtime < fastest_runtime or (fastest_runtime == float('inf') and size < corresponding_size):
                fastest_runtime = runtime
                corresponding_size = size
        if corresponding_size != float('inf'):
            fastest_runtimes[hash] = fastest_runtime
            corresponding_sizes[hash] = corresponding_size
    return fastest_runtimes, corresponding_sizes

def statistics(runtimes_A, runtimes_B, sizes_A, sizes_B, nnz, rows):
    unique_solves_A = 0
    unique_solves_B = 0
    max_speedup = 0
    max_compression = 0
    runtimes_rel, sizes_rel, hashes = relative((runtimes_A, runtimes_B), (sizes_A, sizes_B))
    for runtime_rel, size_rel, hash in zip(runtimes_rel, sizes_rel, hashes):
        if runtime_rel == 0:
            unique_solves_A += 1
        elif runtime_rel == float('inf'):
            unique_solves_B += 1
        else:
            max_speedup = max(max_speedup, 1 / runtime_rel)
        max_compression = max(max_compression, 1 / size_rel)
    print(f"Maximum speedup: {max_speedup:.2f}x")
    print(f"Maximum compression: {max_compression:.2f}x")
    print(f"Unique solves by A: {unique_solves_A}")
    print(f"Unique solves by B: {unique_solves_B}")

def filter_matrices(dictionary, set_of_hashes):
    return { hash : value for hash, value in dictionary.items() if hash in set_of_hashes }

for conf in configurations:
    print(f"Processing configuration: {conf}")
    conf_precision_generality_tag = conf.get_precision_generality_tag()
    conf_precision_generality_cache_tag = conf.get_precision_generality_cache_tag()
    conf_generality_tag = conf.get_generality_tag()
    conf_runtime = { algorithm : { hash : runtime for hash, runtime in algorithm_runtime.items() } for algorithm, algorithm_runtime in runtime_dict[conf_precision_generality_cache_tag].items() }
    conf_size = { algorithm : { hash : size for hash, size in algorithm_size.items() } for algorithm, algorithm_size in sizes_dict[conf_precision_generality_tag].items() }
    
    cusparse_runtimes, cusparse_fastest_sizes = runtime_and_size_of_fastest(conf_runtime, conf_size, cusparse)
    cusparse_runtimes = { hash : runtime if runtime is not None else float('inf') for hash, runtime in cusparse_runtimes.items() }
    dtANS_runtimes, dtANS_sizes = runtime_and_size_of_fastest(conf_runtime, conf_size, csr_dtANS)
    dtANS_runtimes = { hash : runtime if runtime is not None else float('inf') for hash, runtime in dtANS_runtimes.items() }
    cusparse_smallest_sizes = { hash : min(conf_size[algorithm][hash] for algorithm in cusparse if hash in conf_size[algorithm]) for hash in cusparse_fastest_sizes }

    cusparse_runtimes_supported = filter_matrices(cusparse_runtimes, supported_matrices)
    dtANS_runtimes_supported = filter_matrices(dtANS_runtimes, supported_matrices)
    cusparse_fastest_sizes_supported = filter_matrices(cusparse_fastest_sizes, supported_matrices)
    cusparse_smallest_sizes_supported = filter_matrices(cusparse_smallest_sizes, supported_matrices)
    dtANS_sizes_supported = filter_matrices(dtANS_sizes, supported_matrices)

    relative_plot(dtANS_sizes_supported, cusparse_fastest_sizes_supported, dtANS_runtimes_supported, cusparse_runtimes_supported, 
        "Relative size of CSR-dtANS vs fastest cuSPARSE",
        "Relative runtime of CSR-dtANS vs fastest cuSPARSE", 
        nnz_per_row[conf_generality_tag],
        os.path.join(dir_plots, f"speedup_{conf_precision_generality_cache_tag}.pdf"),
        lambda hash: 9 if conf.cache == 'warm' and (cusparse_fastest_sizes_supported[hash] > CACHE) else 3
    )
    size_plot(cusparse_smallest_sizes_supported,
        dtANS_sizes_supported,
        f"Size of smallest cuSPARSE format ({', '.join(cusparse.keys())})",
        "Size of CSR-dtANS",
        nnz_per_row[conf_generality_tag],
        VRAM,
        48 << 10 if conf.precision == '32' else 64 << 10,
        os.path.join(dir_plots, f"size_{conf_precision_generality_tag}.pdf"),
        lambda hash: 15 if dtANS_runtimes_supported[hash] != float('inf') and cusparse_runtimes_supported[hash] == float('inf') else 3
    )
    statistics(dtANS_runtimes_supported, cusparse_runtimes_supported, dtANS_sizes_supported, cusparse_smallest_sizes_supported, nnz_dict[conf_generality_tag], nrows_dict)
    success_table(dtANS_sizes, cusparse_smallest_sizes,
        [10, 15],
        [10],
        nnz_dict[conf_generality_tag],
        nnz_per_row[conf_generality_tag],
        os.path.join(dir_tables, f"compression_{conf_precision_generality_tag}.tex")
    )
    success_table(dtANS_runtimes, cusparse_runtimes,
        [20, 25],
        [10],
        nnz_dict[conf_generality_tag],
        nnz_per_row[conf_generality_tag],
        os.path.join(dir_tables, f"speedup_{conf_precision_generality_cache_tag}.tex")
    )
