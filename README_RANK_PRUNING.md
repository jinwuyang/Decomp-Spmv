# RANK BEST Candidate Pruning Strategy

This document describes the current basic pruning and ordering strategy used by
the RANK BEST benchmark paths. The implementation is in
`src/executables/benchmark.cpp`, mainly `prune_and_sort_rank_candidates(...)`.

## Scope

The pruning layer is applied before measured tuning for these benchmark entries:

- `CSR-dtANS_RANK_BEST`
- `CSR-dtANS_RANK_BEST_ALL`
- `CSR-dtANS_RANK_NN_BEST`
- `CSR-dtANS_RANK_ADAPTIVE`
- RANK family BEST entries such as row/multi/fixed family searches

The goal is not to replace measured tuning. The goal is to run likely-fast
candidates first and skip candidates that are structurally unlikely to be fast
for the current matrix.

## Matrix Features

For each matrix, the benchmark computes these structural features from CSR row
lengths:

- `nrows`: number of rows.
- `nnz`: number of nonzeros.
- `min_row`: shortest row length.
- `max_row`: longest row length.
- `empty_rows`: number of zero-length rows.
- `rows_le_1`, `rows_le_2`, `rows_le_4`, `rows_le_8`, `rows_le_16`,
  `rows_le_32`: short-row counters.
- `avg_row = nnz / nrows`: average row length.
- `short4_ratio = rows_le_4 / nrows`: fraction of rows with at most 4 nnz.
- `max_to_avg = max_row / avg_row`: row imbalance indicator.
- `row_cv = stddev(row_length) / avg_row`: row-length coefficient of variation.

The benchmark prints a summary like:

```text
rank best all matrix analysis: nrows=... nnz=... avg_row=... min_row=...
max_row=... rows<=4=... short4_ratio=... max/avg=... row_cv=...
policy=... alpha=(2,64,256) beta=16 gamma=2 candidates_in=...
kept=... pruned=... pruning=on
```

## Device-Aware Policy Layer

The current ordering policy follows a five-stage hierarchy. It is used to bias
candidate order and to prune only obviously wasteful cases.

```text
rho = max_row / avg_row
cv  = row_stddev / avg_row

if rho >= beta or cv >= gamma:
    policy = FIXED_CHUNK
elif avg_row <= alpha1:
    policy = ROW_MULTI
elif avg_row <= alpha2:
    policy = ROW_SCALAR
elif avg_row <= alpha3:
    policy = WARP_VECTOR
else:
    policy = BLOCK_STREAM
```

Default thresholds:

```text
alpha1 = 2
alpha2 = 64
alpha3 = 256
beta   = 16
gamma  = 2.0
```

They can be tuned without recompilation:

```bash
CSR_DTANS_PRUNE_ALPHA1=2
CSR_DTANS_PRUNE_ALPHA2=64
CSR_DTANS_PRUNE_ALPHA3=256
CSR_DTANS_PRUNE_LONGTAIL_RATIO=16
CSR_DTANS_PRUNE_CV=2.0
```

## Candidate Classes

The pruning code recognizes these candidate classes.

### ROW Class

One thread handles one or more complete rows.

- `CSR_SIMPLE_ROW`
- `CSR-dtANS_RANKK`
- `CSR-dtANS_RANK_MULTIK_RR`

For `CSR-dtANS_RANKK`, `R = 1`.

For `CSR-dtANS_RANK_MULTIK_RR`, one thread handles `R` consecutive rows.

The estimated average thread work is:

```text
avg_elems_per_thread = avg_row * rows_per_thread
```

### FIXED Class

One thread handles a fixed number of rank words or elements.

- `CSR_SIMPLE_FIXEDE`
- `CSR-dtANS_RANK_FIXEDK_WW`
- `CSR-dtANS_RANK_FIXED0_WW`

For packed RANK where `K > 0`:

```text
pairs_per_word = 32 / K
elements_per_thread = W * pairs_per_word
```

For `K = 0`, the stream is pure escape payload, so `W` is treated as the
number of elements handled by one thread:

```text
elements_per_thread = W
```

### Other Classes

The pruning code also recognizes these vector row candidates:

- `CSR-dtANS_RANK_WARPK`: one warp handles one row.
- `CSR-dtANS_RANK_BLOCKK`: one block handles one row.

`WARP` candidates are preferred for medium rows. They are pruned only for very
short rows, where a warp per row wastes nearly all lanes:

```text
avg_row <= alpha1 and max_row <= 4
```

`BLOCK` candidates are preferred only for very long rows. They are pruned when
all rows are short enough that a whole block per row is structurally wasteful:

```text
avg_row <= 8 and max_row <= 32
```

Row-delta candidates are still kept and only sorted after the recognized
classes. They are not aggressively pruned by the current basic structural
rules.

## ROW Pruning Rule

The ROW class is pruned only when multi-row-per-thread work becomes too large.

Default row limits:

```text
if avg_row <= 4:   row_limit = 64
if avg_row <= 8:   row_limit = 80
if avg_row <= 16:  row_limit = 96
otherwise:         row_limit = 128
```

The candidate is pruned when:

```text
rows_per_thread > 2
and avg_row * rows_per_thread > row_limit
```

There is also a long-row guard:

```text
rows_per_thread > 2
and avg_row >= 32
```

Reason: if rows are already long, merging many rows into one thread increases
serial work per thread and usually hurts load balance and latency hiding. The
rule keeps `R=1` and `R=2` as safety baselines.

The row limit can be overridden:

```bash
CSR_DTANS_PRUNE_ROW_MAX_AVG_ELEMS=128
```

## FIXED Pruning Rule

The FIXED class is pruned when the estimated elements per thread is too large.

Default fixed limits:

```text
if avg_row <= 2:   fixed_limit = 64
if avg_row <= 4:   fixed_limit = 128
if avg_row <= 8:   fixed_limit = 256
otherwise:         fixed_limit = 512
```

The candidate is pruned when:

```text
elements_per_thread > fixed_limit
```

Reason: very large fixed chunks on short-row matrices tend to cross many row
boundaries. That increases row-search cost, boundary handling, partial-row
accumulation, and atomics. These candidates are usually slow even if the
compressed stream is small.

The fixed limit can be overridden:

```bash
CSR_DTANS_PRUNE_FIXED_MAX_ELEMS=512
```

## Candidate Ordering Score

After pruning, the remaining candidates are stable-sorted by a cheap structural
score. The score is only used for ordering; measured kernel time still decides
the final winner.

### ROW Score

The ROW target is:

```text
if avg_row <= 2:   target = 8
if avg_row <= 4:   target = 16
if avg_row <= 8:   target = 24
otherwise:         target = 32
```

The score is approximately:

```text
logical_threads = ceil(nrows / rows_per_thread)

row_score =
    logical_threads
  + abs(avg_row * rows_per_thread - target) * 1000
  + pair_bits_order_score * 200
  + imbalance_penalty
```

If `max_to_avg >= 16`, an extra penalty proportional to `rows_per_thread` is
added, because high imbalance makes multi-row-per-thread candidates riskier.

### FIXED Score

The FIXED target is:

```text
if avg_row <= 2:   target = 16
if avg_row <= 4:   target = 32
if avg_row <= 8:   target = 64
if avg_row <= 16:  target = 64
otherwise:         target = 128
```

The score is approximately:

```text
chunk_count = ceil(nnz / elements_per_thread)

fixed_score =
    family_bias
  + chunk_count
  + abs(elements_per_thread - target) * 1200
  + pair_bits_order_score * 200
  + oversize_penalty
```

`family_bias` is now selected from the policy layer. `FIXED_CHUNK` gives fixed
candidates the best bias; `ROW_MULTI` and `ROW_SCALAR` favor row candidates;
`WARP_VECTOR` favors warp-per-row; and `BLOCK_STREAM` favors block-per-row.

### Pair-Bit Ordering

The pair-bit preference used only for tie-breaking and ordering is:

```text
8, 16, 4, 32, 2, 1, 0
```

This reflects a practical bias:

- `K=8` is often a good balance between compact base stream and modest escape
  pressure.
- `K=16` and `K=4` are common alternatives.
- `K=32` may compress values well but can have larger tables or less packing.
- `K=2`, `K=1`, and `K=0` are more specialized and are tried later unless the
  structural score makes them attractive.

## Why Sorting Helps

The benchmark has a runtime cutoff mechanism. Once a candidate has produced a
valid best kernel time, later candidates can stop early when their measured run
already exceeds the current best.

Therefore, sorting likely-fast candidates first improves tuning speed even if
no candidate is pruned.

## Dynamic First-Run Pruning

Each kernel benchmark still records one cold-start run separately. The dynamic
pruning rule ignores that cold-start time and looks at the first normal
measured decomp+spmv run.

When a best candidate already exists:

```text
best_avg = best_total_kernel_time / measured_runs
first_run_cutoff = best_avg * slowdown + slack
```

Defaults:

```text
slowdown = 1.50
slack    = 2 microseconds
```

If the first non-cold-start run of a new candidate exceeds this cutoff, that
candidate stops immediately. Its reported `kernel_s` is scaled to the full
number of measured runs:

```text
estimated_total = elapsed_completed_runs / completed_runs * measured_runs
```

This keeps BEST selection fair: an early-stopped candidate cannot win just
because it only ran one measured iteration.

Runtime controls:

```bash
CSR_DTANS_BEST_FIRST_RUN_SLOWDOWN=1.50
CSR_DTANS_BEST_FIRST_RUN_SLACK_US=2
CSR_DTANS_BEST_FIRST_RUN_PRUNE=0   # disable only first-run pruning
```

## Correctness and Guarantees

The pruning strategy is conservative but not mathematically guaranteed to keep
the globally fastest candidate.

Reasons:

- GPU runtime depends on cache behavior, memory coalescing, occupancy,
  instruction mix, atomics, row-boundary patterns, and the actual selected
  `m/n` split.
- Matrix-level features such as `avg_row` and `max_row` cannot fully predict
  per-warp behavior.
- Compression ratio alone is not a reliable speed predictor.

For a no-risk full measured search, disable pruning:

```bash
CSR_DTANS_PRUNE=0 ./bin/32_0/benchmark ...
```

To inspect every pruned candidate and its reason:

```bash
CSR_DTANS_PRUNE_VERBOSE=1 ./bin/32_0/benchmark ...
```

## Recommended Usage

Fast conservative search:

```bash
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 3 CSR-dtANS_RANK_BEST_ALL
```

Verbose pruning diagnostics:

```bash
CSR_DTANS_PRUNE_VERBOSE=1 \
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 3 CSR-dtANS_RANK_BEST_ALL
```

Full search without pruning:

```bash
CSR_DTANS_PRUNE=0 \
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 3 CSR-dtANS_RANK_BEST_ALL
```

More permissive pruning:

```bash
CSR_DTANS_PRUNE_ROW_MAX_AVG_ELEMS=256 \
CSR_DTANS_PRUNE_FIXED_MAX_ELEMS=1024 \
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 3 CSR-dtANS_RANK_BEST_ALL
```

Neural-network assisted search:

```bash
CSR_DTANS_RANK_NN_MODEL=/path/to/rank_nn_model.txt \
CSR_DTANS_RANK_NN_TOPK=32 \
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 7 CSR-dtANS_RANK_NN_BEST
```

Train the model from previous benchmark CSV rows:

```bash
python3 reproduce/train_rank_nn_selector.py \
    all_mtx_benchmark_results.csv \
    -o rank_nn_model.txt
```

`CSR-dtANS_RANK_NN_BEST` first applies the same structural feature analysis,
then ranks candidates with a small one-hidden-layer MLP. Only the best `Top-K`
and a few guard candidates are measured, so the final winner is still selected
by real decomp+spmv kernel time. If no model file is provided, it falls back to
the deterministic structural score and still behaves as a faster measured
search.

Timing variance controls:

```bash
CSR_DTANS_BEST_MIN_CUTOFF_RUNS=2 \
CSR_DTANS_BEST_FIRST_RUN_SLOWDOWN=1.5 \
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 7 CSR-dtANS_RANK_NN_BEST
```

`CSR_DTANS_BEST_MIN_CUTOFF_RUNS` prevents a candidate from being pruned by a
single noisy measured run. Increase it to `3` or `4` for very short kernels; set
it to `1` for the fastest but most aggressive search.
