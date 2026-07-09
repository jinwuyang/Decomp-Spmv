#!/usr/bin/env python3

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path


FEATURE_DIM = 48
WARP_SIZE = 32
np = None


def positive_float(value, default=0.0):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) and parsed > 0.0 else default


def positive_int(value, default=0):
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def parse_mtx_row_lengths(path):
    row_lengths = None
    try:
        with Path(path).open("r", encoding="utf-8", errors="ignore") as handle:
            header = handle.readline().strip().split()
            symmetric = len(header) >= 5 and header[4].lower() == "symmetric"
            dims = None
            for line in handle:
                if not line or line.startswith("%"):
                    continue
                dims = line.split()
                break
            if not dims or len(dims) < 3:
                return None
            nrows = int(dims[0])
            ncols = int(dims[1])
            row_lengths = np.zeros(nrows, dtype=np.int64)
            for line in handle:
                if not line or line.startswith("%"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                row = int(parts[0]) - 1
                col = int(parts[1]) - 1
                if 0 <= row < nrows:
                    row_lengths[row] += 1
                if symmetric and row != col and 0 <= col < nrows and nrows == ncols:
                    row_lengths[col] += 1
    except OSError:
        return None
    except ValueError:
        return None
    return row_lengths


def matrix_features(row, row_stats_cache, use_mtx_stats):
    nrows = positive_int(row.get("nrows"))
    nnz = positive_int(row.get("nnz"))
    lengths = None
    matrix_path = row.get("matrix", "")
    if use_mtx_stats and matrix_path:
        if matrix_path not in row_stats_cache:
            row_stats_cache[matrix_path] = parse_mtx_row_lengths(matrix_path)
        lengths = row_stats_cache[matrix_path]

    if lengths is not None and len(lengths) > 0:
        nrows = len(lengths)
        nnz = int(lengths.sum())
        min_row = int(lengths.min())
        max_row = int(lengths.max())
        empty_rows = int((lengths == 0).sum())
        rows_le_1 = int((lengths <= 1).sum())
        rows_le_2 = int((lengths <= 2).sum())
        rows_le_4 = int((lengths <= 4).sum())
        rows_le_8 = int((lengths <= 8).sum())
        rows_le_16 = int((lengths <= 16).sum())
        rows_le_32 = int((lengths <= 32).sum())
        avg_row = float(nnz) / max(1, nrows)
        stddev = float(lengths.astype(np.float64).std())
    else:
        avg_row = float(nnz) / max(1, nrows)
        min_row = 0
        max_row = 0
        empty_rows = 0
        rows_le_1 = 0
        rows_le_2 = 0
        rows_le_4 = 0
        rows_le_8 = 0
        rows_le_16 = 0
        rows_le_32 = 0
        stddev = 0.0

    max_to_avg = float(max_row) / avg_row if avg_row > 0.0 else 0.0
    row_cv = stddev / avg_row if avg_row > 0.0 else 0.0
    short4_ratio = float(rows_le_4) / max(1, nrows)
    return {
        "nrows": nrows,
        "nnz": nnz,
        "min_row": min_row,
        "max_row": max_row,
        "empty_rows": empty_rows,
        "rows_le_1": rows_le_1,
        "rows_le_2": rows_le_2,
        "rows_le_4": rows_le_4,
        "rows_le_8": rows_le_8,
        "rows_le_16": rows_le_16,
        "rows_le_32": rows_le_32,
        "avg_row": avg_row,
        "max_to_avg": max_to_avg,
        "row_cv": row_cv,
        "short4_ratio": short4_ratio,
    }


def pairs_per_word(pair_bits):
    if pair_bits <= 0:
        return 32
    return max(1, 32 // pair_bits)


def policy_index(features):
    if features["max_to_avg"] >= 16.0 or features["row_cv"] >= 2.0:
        return 4
    if features["avg_row"] <= 2.0:
        return 0
    if features["avg_row"] <= 64.0:
        return 1
    if features["avg_row"] <= 256.0:
        return 2
    return 3


def parse_algorithm(algorithm):
    params = {
        "family": 11,
        "pair_bits": 0,
        "delta_bits": -1,
        "value_bits": -1,
        "auto_bits": 1,
        "rows_per_thread": 1,
        "chunk_words": 0,
        "group_threads": 1,
        "rows_per_group": 1,
        "rows_per_warp": 1,
        "simple_elements": 0,
    }
    m = re.fullmatch(r"CSR_SIMPLE_ROW(?:_B(\d+))?", algorithm)
    if m:
        params["family"] = 0
        if m.group(1) is not None:
            params["group_threads"] = int(m.group(1))
        return params
    m = re.fullmatch(r"CSR_(?:SIMPLE_)?FIXED(\d+)(?:_B(\d+))?", algorithm)
    if m:
        params["family"] = 1
        params["simple_elements"] = int(m.group(1))
        if m.group(2) is not None:
            params["group_threads"] = int(m.group(2))
        return params
    m = re.fullmatch(r"CSR-dtANS_RANK_MULTI(\d+)_R(\d+)(?:_M(\d+)_N(\d+))?(?:_B(\d+))?", algorithm)
    if m:
        params["family"] = 2 if int(m.group(2)) <= 1 else 3
        params["pair_bits"] = int(m.group(1))
        params["rows_per_thread"] = int(m.group(2))
        if m.group(3) is not None:
            params["delta_bits"] = int(m.group(3))
            params["value_bits"] = int(m.group(4))
            params["auto_bits"] = 0
        if m.group(5) is not None:
            params["group_threads"] = int(m.group(5))
        return params
    m = re.fullmatch(r"CSR-dtANS_RANK_FIXED(\d+)_W(\d+)(?:_M(\d+)_N(\d+))?(?:_B(\d+))?", algorithm)
    if m:
        params["family"] = 4
        params["pair_bits"] = int(m.group(1))
        params["chunk_words"] = int(m.group(2))
        if m.group(3) is not None:
            params["delta_bits"] = int(m.group(3))
            params["value_bits"] = int(m.group(4))
            params["auto_bits"] = 0
        if m.group(5) is not None:
            params["group_threads"] = int(m.group(5))
        return params
    m = re.fullmatch(r"CSR-dtANS_RANK_WARP(\d+)(?:_M(\d+)_N(\d+))?(?:_B(\d+))?", algorithm)
    if m:
        params["family"] = 5
        params["pair_bits"] = int(m.group(1))
        if m.group(2) is not None:
            params["delta_bits"] = int(m.group(2))
            params["value_bits"] = int(m.group(3))
            params["auto_bits"] = 0
        if m.group(4) is not None:
            params["group_threads"] = int(m.group(4))
        return params
    m = re.fullmatch(r"CSR-dtANS_RANK_REG(\d+)(?:_M(\d+)_N(\d+))?(?:_B(\d+))?", algorithm)
    if m:
        params["family"] = 2
        params["pair_bits"] = int(m.group(1))
        if m.group(2) is not None:
            params["delta_bits"] = int(m.group(2))
            params["value_bits"] = int(m.group(3))
            params["auto_bits"] = 0
        if m.group(4) is not None:
            params["group_threads"] = int(m.group(4))
        return params
    m = re.fullmatch(r"CSR-dtANS_RANK_SELL(\d+)_S(\d+)(?:_M(\d+)_N(\d+))?(?:_B(\d+))?", algorithm)
    if m:
        params["family"] = 5
        params["pair_bits"] = int(m.group(1))
        params["rows_per_warp"] = int(m.group(2))
        if m.group(3) is not None:
            params["delta_bits"] = int(m.group(3))
            params["value_bits"] = int(m.group(4))
            params["auto_bits"] = 0
        if m.group(5) is not None:
            params["group_threads"] = int(m.group(5))
        return params
    m = re.fullmatch(r"CSR-dtANS_RANK_BLOCK(\d+)(?:_M(\d+)_N(\d+))?", algorithm)
    if m:
        params["family"] = 6
        params["pair_bits"] = int(m.group(1))
        if m.group(2) is not None:
            params["delta_bits"] = int(m.group(2))
            params["value_bits"] = int(m.group(3))
            params["auto_bits"] = 0
        return params
    m = re.fullmatch(r"CSR-dtANS_RANK_ROWDELTA(\d+)_C(\d+)_M(\d+)(?:_N(\d+))?(?:_B(\d+))?", algorithm)
    if m:
        params["family"] = 10
        params["pair_bits"] = int(m.group(1))
        params["rows_per_warp"] = int(m.group(2))
        params["delta_bits"] = int(m.group(3))
        row_bits = int(math.log2(max(1, params["rows_per_warp"])))
        params["value_bits"] = int(m.group(4)) if m.group(4) is not None else params["pair_bits"] - row_bits - params["delta_bits"]
        params["auto_bits"] = 0
        if m.group(5) is not None:
            params["group_threads"] = int(m.group(5))
        return params
    m = re.fullmatch(r"CSR-dtANS_RANK(\d+)(?:_M(\d+)_N(\d+))?(?:_B(\d+))?", algorithm)
    if m:
        params["family"] = 2
        params["pair_bits"] = int(m.group(1))
        if m.group(2) is not None:
            params["delta_bits"] = int(m.group(2))
            params["value_bits"] = int(m.group(3))
            params["auto_bits"] = 0
        if m.group(4) is not None:
            params["group_threads"] = int(m.group(4))
        return params
    return params


def candidate_features(row, row_stats_cache, use_mtx_stats):
    features = np.zeros(FEATURE_DIM, dtype=np.float64)
    mf = matrix_features(row, row_stats_cache, use_mtx_stats)
    nrows = max(1.0, float(mf["nrows"]))
    features[0] = 1.0
    features[1] = math.log1p(mf["nrows"]) / 20.0
    features[2] = math.log1p(mf["nnz"]) / 25.0
    features[3] = math.log1p(mf["avg_row"]) / 10.0
    features[4] = math.log1p(mf["max_row"]) / 12.0
    features[5] = math.log1p(mf["min_row"]) / 8.0
    features[6] = mf["short4_ratio"]
    features[7] = mf["rows_le_1"] / nrows
    features[8] = mf["rows_le_2"] / nrows
    features[9] = mf["rows_le_8"] / nrows
    features[10] = mf["rows_le_16"] / nrows
    features[11] = mf["rows_le_32"] / nrows
    features[12] = math.log1p(mf["max_to_avg"]) / 8.0
    features[13] = math.log1p(mf["row_cv"]) / 4.0
    features[14] = mf["empty_rows"] / nrows
    features[15 + policy_index(mf)] = 1.0

    parsed = parse_algorithm(row.get("algorithm", ""))
    family = parsed["family"]
    if 0 <= family <= 10:
        features[23 + family] = 1.0
    pair_bits = parsed["pair_bits"]
    ppw = pairs_per_word(pair_bits)
    elements_per_thread = 0
    if family == 4:
        elements_per_thread = parsed["chunk_words"] if pair_bits == 0 else parsed["chunk_words"] * ppw
    elif family == 1:
        elements_per_thread = parsed["simple_elements"]
    parallel_round_ratio = 0.0
    if family == 5:
        parallel_round_ratio = mf["avg_row"] / max(1.0, WARP_SIZE * ppw)
    elif family == 6:
        parallel_round_ratio = mf["avg_row"] / max(1.0, 256.0 * ppw)

    stream_ops = positive_float(row.get("rank_total_128b_est"), 0.0)
    features[20] = pair_bits / 32.0
    features[21] = ppw / 32.0
    features[22] = float(parsed["auto_bits"])
    features[34] = parsed["rows_per_thread"] / 8.0
    features[35] = math.log1p(parsed["chunk_words"]) / 8.0
    features[36] = math.log1p(parsed["group_threads"]) / math.log(1025.0)
    features[37] = parsed["rows_per_group"] / 64.0
    features[38] = parsed["rows_per_warp"] / 32.0
    features[39] = -1.0 if parsed["auto_bits"] else parsed["delta_bits"] / 32.0
    features[40] = -1.0 if parsed["auto_bits"] else parsed["value_bits"] / 32.0
    features[41] = math.log2(parsed["rows_per_warp"]) / 5.0 if parsed["rows_per_warp"] > 1 else 0.0
    features[42] = math.log1p(stream_ops) / 20.0
    features[43] = math.log1p(elements_per_thread) / 10.0
    features[44] = parallel_round_ratio
    features[45] = 1.0 if policy_index(mf) == 4 else 0.0
    features[46] = 0.5
    features[47] = 1.0
    return features


def read_examples(csv_paths, include_simple, use_mtx_stats):
    rows = []
    for path in csv_paths:
        with Path(path).open(newline="") as handle:
            reader = csv.DictReader(handle)
            rows.extend(reader)

    by_matrix = defaultdict(list)
    for row in rows:
        if row.get("success") != "SUCCESS":
            continue
        algorithm = row.get("algorithm", "")
        if not algorithm.startswith("CSR-dtANS_RANK") and not (include_simple and algorithm.startswith("CSR_SIMPLE")):
            continue
        time_ms = positive_float(row.get("kernel_avg_ms"))
        if time_ms <= 0.0:
            continue
        by_matrix[row.get("matrix", "")].append(row)

    row_stats_cache = {}
    x_rows = []
    y_rows = []
    for matrix_rows in by_matrix.values():
        best_ms = min(positive_float(row.get("kernel_avg_ms")) for row in matrix_rows)
        if best_ms <= 0.0:
            continue
        for row in matrix_rows:
            time_ms = positive_float(row.get("kernel_avg_ms"))
            x_rows.append(candidate_features(row, row_stats_cache, use_mtx_stats))
            y_rows.append(math.log(time_ms / best_ms))

    if not x_rows:
        raise SystemExit("No usable successful RANK rows found in CSV.")
    return np.vstack(x_rows), np.asarray(y_rows, dtype=np.float64)


def train_mlp(x, y, hidden, epochs, lr, seed):
    rng = np.random.default_rng(seed)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    used = scale > 1e-12
    scale[~used] = 1.0
    mean[~used] = 0.0
    x_norm = (x - mean) / scale
    x_norm[:, ~used] = 0.0

    w1 = rng.normal(0.0, 0.05, size=(hidden, FEATURE_DIM))
    w1[:, ~used] = 0.0
    b1 = np.zeros(hidden, dtype=np.float64)
    w2 = rng.normal(0.0, 0.05, size=hidden)
    b2 = float(y.mean())

    batch = min(512, max(32, len(y)))
    for epoch in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch):
            idx = order[start:start + batch]
            xb = x_norm[idx]
            yb = y[idx]
            h_pre = xb @ w1.T + b1
            h = np.tanh(h_pre)
            pred = h @ w2 + b2
            grad = (2.0 / len(idx)) * (pred - yb)

            grad_w2 = h.T @ grad
            grad_b2 = float(grad.sum())
            grad_h = grad[:, None] * w2[None, :]
            grad_pre = grad_h * (1.0 - h * h)
            grad_w1 = grad_pre.T @ xb
            grad_b1 = grad_pre.sum(axis=0)

            w2 -= lr * grad_w2
            b2 -= lr * grad_b2
            w1 -= lr * grad_w1
            b1 -= lr * grad_b1
            w1[:, ~used] = 0.0

        if epoch in {0, epochs - 1} or (epoch + 1) % max(1, epochs // 10) == 0:
            h = np.tanh(x_norm @ w1.T + b1)
            loss = float(np.mean((h @ w2 + b2 - y) ** 2))
            print(f"epoch={epoch + 1} loss={loss:.6g}")

    return mean, scale, w1, b1, w2, b2


def write_model(path, mean, scale, w1, b1, w2, b2):
    path = Path(path)
    hidden = w1.shape[0]
    with path.open("w") as handle:
        handle.write(f"input_dim {FEATURE_DIM}\n")
        handle.write(f"hidden_dim {hidden}\n")
        handle.write("mean " + " ".join(f"{v:.17g}" for v in mean) + "\n")
        handle.write("scale " + " ".join(f"{v:.17g}" for v in scale) + "\n")
        handle.write("w1 " + " ".join(f"{v:.17g}" for v in w1.reshape(-1)) + "\n")
        handle.write("b1 " + " ".join(f"{v:.17g}" for v in b1) + "\n")
        handle.write("w2 " + " ".join(f"{v:.17g}" for v in w2) + "\n")
        handle.write(f"b2 {b2:.17g}\n")


def main():
    parser = argparse.ArgumentParser(description="Train a RANK NN selector model from benchmark CSV files.")
    parser.add_argument("csv", nargs="+", help="Benchmark CSV file(s).")
    parser.add_argument("-o", "--output", default="rank_nn_model.txt", help="Output model text file.")
    parser.add_argument("--hidden", type=int, default=16, help="Hidden layer width.")
    parser.add_argument("--epochs", type=int, default=300, help="Training epochs.")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--include-simple", action="store_true", help="Include CSR_SIMPLE candidates in training.")
    parser.add_argument("--no-mtx-stats", action="store_true", help="Do not parse .mtx files for row-length statistics.")
    args = parser.parse_args()

    global np
    try:
        import numpy as numpy_module
    except ModuleNotFoundError:
        raise SystemExit("numpy is required for training. Install numpy or scipy's dependency set first.")
    np = numpy_module

    x, y = read_examples(args.csv, args.include_simple, not args.no_mtx_stats)
    print(f"training_examples={len(y)} feature_dim={FEATURE_DIM} hidden={args.hidden}")
    mean, scale, w1, b1, w2, b2 = train_mlp(x, y, args.hidden, args.epochs, args.lr, args.seed)
    write_model(args.output, mean, scale, w1, b1, w2, b2)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
