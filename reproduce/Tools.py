import csv
import subprocess
import re
import os

from collections import OrderedDict

from reproduce.Configuration import Configuration

def unique_match_regex(regex: str, text: str) -> str:
    """
    Find a unique match for a regex in the given text.
    
    :param regex: The regular expression pattern to search for.
    :param text: The text to search within.
    :return: The unique match found for the regex in the text.
    """
    matches = re.findall(regex, text, re.MULTILINE)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one match for regex '{regex}', found {len(matches)}")
    return matches[0]

def make(configuration: Configuration) -> None:
    """
    Build the project for the specified configuration.
    
    :param configuration: The Configuration object specifying build parameters.
    """
    configuration_flags = configuration.get_make_flags()

    make_command = ["make", "-j"] + configuration_flags
    result = subprocess.run(make_command, capture_output=True, check=True)
    if result.returncode != 0:
        raise RuntimeError(f"Make failed with error: {result.stderr}")

def matrix_info(configuration: Configuration, mtx_file: str) -> dict:
    """
    Run the matrix_info tool on the given .mtx file and return its properties.
    
    :param configuration: Configuration object specifying build parameters.
    :param mtx_file: Path to the .mtx file to analyze.
    :return: A dictionary with matrix properties such as 'nrows', 'nnz' and 'type'.
    """
    result = subprocess.run([os.path.join("bin", configuration.get_precision_generality_tag(), "matrix_info"), mtx_file], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"matrix_info failed on {mtx_file} with error: {result.stderr}")
    nrows = int(unique_match_regex(r'^nrows: (\d+)$', result.stdout))
    nnz = int(unique_match_regex(r'^nnz: (\d+)$', result.stdout))
    type = unique_match_regex(r'^type: (.+)$', result.stdout)
    return {"nrows": nrows, "nnz": nnz, "type": type}

def benchmark(ncu_path: str, metrics: set, configuration: Configuration, mtx_file: str, algorithms: dict, runs=7) -> dict:
    """
    Run NVIDIA's ncu tool on the given benchmark executable with specified arguments.
    
    :param ncu_path: Path to the ncu executable.
    :param metrics: Set of metrics to collect.
    :param configuration: Configuration object specifying build parameters.
    :param mtx_file: Path to the .mtx file to benchmark.
    :param algorithms: dict of algorithms to benchmark, mapping algorithm names to regex patterns.
    :return: The stdout output from the ncu command.
    """
    res = OrderedDict()
    additional_runs = runs + 1 if configuration.cache == "warm" else runs
    total_runs = additional_runs + 1

    command = [ncu_path, '--metrics', ','.join(metrics), '--csv', '--clock-control', 'none'] + configuration.get_ncu_flags() + [os.path.join("bin", configuration.get_precision_generality_tag(), "benchmark"), f"MM,{mtx_file}", str(additional_runs)] + list(algorithms.keys())
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError(f"benchmark failed on {mtx_file} with error code: {result.returncode}")

    stdout = result.stdout.splitlines()
    line = 0

    while line < len(stdout) and re.match(r'^==(?!(?:PROF== Connected to process \d+ \(.+\)|ERROR== The application returned an error code \(\d+\)\.)).+==.*$', stdout[line]):
        line += 1
    if line >= len(stdout):
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError(f"ncu output parsing failed for {mtx_file}: unexpected end of output")
    
    if re.match(r'^==PROF== Connected to process \d+ \(.+\)$', stdout[line]):
        line += 1
        for algorithm in algorithms.keys():
            match = re.match(rf'^{algorithm} (FAILURE|SUCCESS) (N/A|\d+)$', stdout[line])
            if not match:
                print(result.stdout)
                print(result.stderr)
                raise RuntimeError(f"benchmark output parsing failed for {mtx_file}: expected result line for algorithm '{algorithm}'")
            size = None if match.group(2) == "N/A" else int(match.group(2))
            res[algorithm] = { "Size": size, "Metrics": None if match.group(1) == "FAILURE" else { metric : [] for metric in metrics } }
            line += 1

        if re.match(r'^==PROF== Disconnected from process \d+$', stdout[line]):
            line += 1
    
    match = re.match(r'^==ERROR== The application returned an error code \((\d+)\).$', stdout[line])
    if match:
        line += 1
        error_code = int(match.group(1))
        assert(error_code != 0)
    else:
        error_code = 0

    if line < len(stdout) and stdout[line] == '"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size","Device","CC","Section Name","Metric Name","Metric Unit","Metric Value"':
        reader = csv.DictReader(stdout[line:])
        line = len(stdout)
        rows = list(reader)
        row = 0
        for i, (algorithm, algorithm_res) in enumerate(res.items(), 1):
            if algorithm_res["Metrics"] is None:
                if row < len(rows) and int(rows[row]["Context"]) ==  i:
                    print(result.stdout)
                    print(result.stderr)
                    raise RuntimeError(f"ncu output parsing failed for {mtx_file}, expected no metrics for failed algorithm '{algorithm}'")
                continue
            while row < len(rows) and rows[row]["Context"] == str(i):
                kernel_name = rows[row]["Kernel Name"]
                if re.match(algorithms[algorithm], kernel_name):
                    metric = rows[row]["Metric Name"]
                    if not metric in metrics:
                        print(result.stdout)
                        print(result.stderr)
                        raise RuntimeError(f"Unexpected metric '{metric}' for algorithm '{algorithm}' in file '{mtx_file}'")
                    algorithm_res["Metrics"][metric].append(float(rows[row]["Metric Value"]))
                row += 1
            for metric in metrics:
                if metric not in algorithm_res["Metrics"] or len(algorithm_res["Metrics"][metric]) != total_runs:
                    print(result.stdout)
                    print(result.stderr)
                    raise RuntimeError(f"Got {len(algorithm_res['Metrics'][metric]) if metric in algorithm_res['Metrics'] else '[]'} metrics instead of {total_runs} for metric '{metric}' for algorithm '{algorithm}' in file '{mtx_file}'")
                algorithm_res["Metrics"][metric] = algorithm_res["Metrics"][metric][-runs:]
    
        if row < len(rows):
            print(result.stdout)
            print(result.stderr)
            print(f"Extra rows in ncu output for {mtx_file}:")
            print(rows[row:])
            raise RuntimeError(f"ncu output parsing failed for {mtx_file}, not all rows processed")
    elif len(algorithms) > 0:
        if any(algorithm_res["Metrics"] is not None for algorithm_res in res.values()):
            print(result.stdout)
            print(result.stderr)
            assert(all(algorithm_res["Metrics"] is None or algorithm_res["Metrics"] == {} for algorithm_res in res.values()))
            raise RuntimeError(f"ncu output parsing failed for {mtx_file}, expected metrics section")
        elif stdout[line] != "==WARNING== No kernels were profiled.":
            print(result.stdout)
            print(result.stderr)
            raise RuntimeError(f"ncu output parsing failed for {mtx_file}, expected no kernels profiled warning")
        line += 1

    if line < len(stdout):
        print(result.stdout)
        print(result.stderr)
        print(f"Extra lines in ncu output for {mtx_file}:")
        print(stdout[line:])
        raise RuntimeError(f"ncu output parsing failed for {mtx_file}, not all lines processed")
    
    return res
