# CSR-dtANS Algorithms

本文档描述当前 benchmark 中支持的 SpMV 算法、压缩格式、计时口径和压缩率口径。

## 算法列表

benchmark 命令行最后的参数是算法名，例如：

```bash
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 3 CSR CUSPARSE_BEST CSR-dtANS CSR-dtANS_RANK0 CSR-dtANS_RANK1 CSR-dtANS_RANK2 CSR-dtANS_RANK4 CSR-dtANS_RANK8 CSR-dtANS_RANK16 CSR-dtANS_RANK32
```

当前主要算法如下。

| 算法名 | 含义 |
| --- | --- |
| `COO` | cuSPARSE COO SpMV |
| `CSR` | cuSPARSE CSR SpMV，summary 中 `speedup_vs_CSR` 的默认基准 |
| `CSC` | cuSPARSE CSC SpMV |
| `CSR_SIMPLE_ROW` | 自写 CSR kernel，一个 CUDA 线程处理一行 |
| `CSR_SIMPLE_FIXED<K>` / `CSR_FIXED<K>` | 自写 CSR kernel，一个 CUDA 线程处理连续 `K` 个 nonzero，并用 `atomicAdd` 汇总到行 |
| `SELL` | cuSPARSE SELL SpMV |
| `ELL` | cuSPARSE SlicedEll 的单 slice ELL 版本，等价于 `slice_size=nrows` |
| `CUSPARSE_BEST` | 测试 cuSPARSE COO/CSR/CSC/SELL/ELL 的可用 SpMV 算法和 SELL slice 参数，选择 kernel 时间最短的配置 |
| `CSR-dtANS` | dtANS 压缩格式，kernel 内解压并 SpMV |
| `CSR-dtANS_RANK0` | RANK 边界格式，没有 packed base word，所有 delta/value 都从 escape stream 读取 |
| `CSR-dtANS_RANK1` | RANK 格式，每 32-bit word 编码 32 个 `(delta,value)` pair |
| `CSR-dtANS_RANK2` | RANK 格式，每 32-bit word 编码 16 个 `(delta,value)` pair |
| `CSR-dtANS_RANK4` | RANK 格式，每 32-bit word 编码 8 个 pair |
| `CSR-dtANS_RANK8` | RANK 格式，每 32-bit word 编码 4 个 pair |
| `CSR-dtANS_RANK16` | RANK 格式，每 32-bit word 编码 2 个 pair |
| `CSR-dtANS_RANK32` | RANK 格式，每 32-bit word 编码 1 个 pair |
| `CSR-dtANS_RANK_REG<bits>` | 一线程一行的新 RANK kernel，escape 用 warp 寄存器 A/B 双窗口协作读取并通过 shuffle 分发 |
| `CSR-dtANS_RANK_SELL<bits>_S<slice>` | SELL 布局的 RANK 编码，一个 warp 处理一个 SELL slice，`slice` 支持 1/2/4/8/16/32 |
| `CSR-dtANS_RANK_SELL_BEST` | 实测搜索 SELL-RANK 的 `bits`、`slice` 和 `m/n`，选择 decomp+spmv kernel 最快配置 |
| `CSR-dtANS_RANK_AUTO` / `CSR-dtANS_RANK_BEST` | 模型型自动选择：在 `CSR_SIMPLE_ROW` 和 RANK0/1/2/4/8/16/32 候选中，按估计访存与解码代价选择 |
| `CSR-dtANS_RANK_ADAPTIVE` / `CSR-dtANS_RANK_BEST_PARALLEL` | 实测型自动选择：分别搜索一线程一行和一线程固定元素两类候选，按实际 kernel 时间选择 |
| `CSR-dtANS_RANK_NN_BEST` / `CSR-dtANS_RANK_BEST_NN` | 神经网络辅助实测选择：先用 MLP/结构模型给全局候选排序并保留 Top-K，再只实测这些候选 |
| `CSR-dtANS_RANK_FIXED<bits>_W<n>` | 新 RANK 固定 chunk 并行格式，每个线程每次处理固定 `n` 个 32-bit RANK word |

`CUSPARSE_BEST` 只输出最终选中的 cuSPARSE 格式结果。它不使用 `cusparseSpMV_preprocess`，候选包含 COO/CSR/CSC 的不同 SpMV alg、SELL 的 `S1/S2/S4/S8/S16/S32/S64/S128` 以及 ELL。如果需要保留基础候选的详细行，可以同时显式传入：

```bash
COO CSR CSC SELL ELL CUSPARSE_BEST
```

RANK_REG 用法示例：

```bash
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 7 \
  CSR-dtANS_RANK8 CSR-dtANS_RANK_REG8
```

固定 m/n：

```bash
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 7 \
  CSR-dtANS_RANK_REG8_M3_N5
```

固定 RANK_REG 的 block thread 数：

```bash
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 7 \
  CSR-dtANS_RANK_REG8_B256 CSR-dtANS_RANK_REG8_M3_N5_B256
```

`CSR-dtANS_RANK_REG<bits>` 自动搜索 m/n 时会同时实测 `B1024/B512/B256/B128`。
如果设置 `CSR_DTANS_RANK_REG_BLOCK_THREADS=256`，则只使用该 block thread 数。

除 `RANK_REG` 外，以下 kernel 也支持在算法名末尾追加 `_B<threads>` 手动指定 CUDA block 线程数：

```bash
CSR-dtANS_B256
CSR-dtANS_PERMUTED_B256
CSR-dtANS_RANK8_B256
CSR-dtANS_RANK8_M3_N5_B256
CSR-dtANS_RANK_MULTI8_R4_B256
CSR-dtANS_RANK_FIXED8_W2_B256
CSR-dtANS_RANK_WARP8_B256
CSR-dtANS_RANK_ROWDELTA8_C4_M3_B256
CSR-dtANS_RANK_SELL8_S32_B256
CSR_SIMPLE_ROW_B256
CSR_SIMPLE_FIXED8_B256
```

`_B<threads>` 只接受 `32/64/128/256/512/1024`。对 warp 交错流格式，它只改变每个 block 放多少个 warp，不改变压缩流顺序；对 `CSR_SIMPLE` 和 `RANK_FIXED`，它改变每个 block 聚合多少个 thread/chunk。`CSR-dtANS_RANK_BLOCK<bits>` 暂不支持这个通用 `_B`，因为它的 block 线程数就是“一个 block 协作处理一行”的算法参数，不能和普通 launch 调度参数混用。

未写 `_B` 时默认保持旧值，也可以用环境变量改默认：

```bash
CSR_DTANS_BLOCK_THREADS=256              # 全局兜底
CSR_DTANS_DTANS_BLOCK_THREADS=256
CSR_DTANS_RANK_BLOCK_THREADS=256
CSR_DTANS_RANK_FIXED_BLOCK_THREADS=256
CSR_DTANS_RANK_WARP_BLOCK_THREADS=256
CSR_DTANS_RANK_ROWDELTA_BLOCK_THREADS=256
CSR_DTANS_RANK_SELL_BLOCK_THREADS=256
CSR_DTANS_SIMPLE_CSR_BLOCK_THREADS=256
```

SELL-RANK 用法示例：

```bash
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 7 \
  SELL CSR-dtANS_RANK_SELL8_S32 CSR-dtANS_RANK_SELL8_S16
```

固定 SELL-RANK 的 m/n：

```bash
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 7 \
  CSR-dtANS_RANK_SELL8_S32_M3_N5
```

自动搜索 SELL-RANK：

```bash
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 7 \
  SELL CSR-dtANS_RANK_SELL_BEST
```

目录输入模式默认会自动检测当前可见 CUDA GPU 数量，并启动相同数量的 worker：

```bash
./bin/32_0/benchmark "/path/to/matrix_folder" 3 CSR CSR-dtANS_RANK_ADAPTIVE
```

也可以通过命令行限制使用的 GPU 数量，使用前 `N` 张可见设备：

```bash
./bin/32_0/benchmark "/path/to/matrix_folder" 3 --gpus 2 CSR CSR-dtANS_RANK_BEST_ALL
```

或者指定具体设备编号：

```bash
./bin/32_0/benchmark "/path/to/matrix_folder" 3 --devices 0,2 CSR CSR-dtANS_RANK_BEST_ALL
```

每个 worker 固定绑定一张 GPU，并从目录递归找到的 `.mtx` 列表中动态领取矩阵。单个矩阵内部仍按传入算法顺序执行；多个矩阵会在多张 GPU 上并行执行。aggregate CSV 写入会串行加锁，避免多 worker 追加同一个文件时写乱。

## 神经网络辅助 BEST

`CSR-dtANS_RANK_NN_BEST` 用神经网络加速“选择压缩配置”的搜索。它不会直接相信模型输出的 winner，而是：

```text
1. 生成和 RANK_BEST_ALL 相同的候选池
2. 用结构剪枝和 NN/结构 fallback 给候选排序
3. 默认只实测 Top-K 候选和少量 guard 候选
4. 最终 selected_config 仍然由真实 decomp+spmv kernel 时间决定
```

没有提供模型文件时会自动退化为结构模型排序，仍然能减少候选数量：

```bash
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 7 CSR CSR-dtANS_RANK_NN_BEST
```

使用训练好的模型：

```bash
CSR_DTANS_RANK_NN_MODEL=/path/to/rank_nn_model.txt \
CSR_DTANS_RANK_NN_TOPK=32 \
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 7 CSR CSR-dtANS_RANK_NN_BEST
```

模型文件是纯文本 MLP，格式如下：

```text
input_dim 48
hidden_dim H
mean <48 doubles>        # 可省略，默认全 0
scale <48 doubles>       # 可省略，默认全 1
w1 <H * 48 doubles>
b1 <H doubles>
w2 <H doubles>
b2 <double>
```

可以从已有 benchmark CSV 训练一个模型：

```bash
python3 reproduce/train_rank_nn_selector.py \
    all_mtx_benchmark_results.csv \
    -o rank_nn_model.txt \
    --hidden 16 \
    --epochs 300
```

如果 CSV 中的 `matrix` 路径在当前机器不可访问，可以禁用 `.mtx` 行长统计解析：

```bash
python3 reproduce/train_rank_nn_selector.py \
    all_mtx_benchmark_results.csv \
    -o rank_nn_model.txt \
    --no-mtx-stats
```

常用控制项：

```text
CSR_DTANS_RANK_NN_TOPK=32              # NN 排序后实测多少个候选
CSR_DTANS_RANK_NN_MEASURE_ALL=1        # 只排序，不 Top-K 过滤
CSR_DTANS_RANK_NN_PREFILTER=0          # 关闭结构预剪枝
CSR_DTANS_RANK_NN_GUARD=0              # 关闭保底候选
CSR_DTANS_RANK_NN_VERBOSE=1            # 打印 NN 排序明细
CSR_DTANS_BEST_MIN_CUTOFF_RUNS=2       # BEST early-stop 前至少累计几次 measured run
CSR_DTANS_BEST_FIRST_RUN_PRUNE=0       # 关闭基于早期 measured run 的剪枝
```

如果要覆盖更大的搜索池：

```bash
CSR_DTANS_RANK_NN_MODEL=/path/to/rank_nn_model.txt \
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 7 CSR-dtANS_RANK_NN_BEST_EXHAUSTIVE
```

## 基础 CSR 格式

`CSR` 使用 cuSPARSE CSR SpMV。矩阵静态大小为：

```text
CSR bytes = (nrows + 1) * sizeof(index_t)
          + nnz * sizeof(index_t)
          + nnz * sizeof(value_t)
```

在 `PRECISION=32` 时，`index_t=uint32_t`，`value_t=float`，所以：

```text
CSR bytes = (nrows + 1) * 4 + nnz * 8
```

## dtANS 格式

`CSR-dtANS` 先对 CSR 的列索引做 delta 编码：

```text
delta_i = col_i - previous_col
```

然后分别对：

```text
col_delta
value
```

建立 dtANS 编码表。压缩后的数据按 warp 交错方式存储，每个线程负责一行，kernel 中边解码边执行 SpMV。

dtANS 的矩阵大小统计为：

```text
dtANS bytes = stream bytes
            + warp stream pointer bytes
            + delta decode table bytes
            + value decode table bytes
            + value payload table bytes
```

## RANK 格式

RANK 系列方法也是一线程一行，但不使用 ANS 状态机，而是将高频 `col_delta` 和 `value` 映射成 rank 编号。

每个 `(col_delta,value)` pair 使用固定 bit 数：

```text
pair_bits = m + n
```

其中：

```text
m = col_delta rank bits
n = value rank bits
```

pair 的 bit 布局为：

```text
高 m bit: delta_rank
低 n bit: value_rank
```

rank 0 表示 escape：

```text
delta_rank = 0 -> 从 escape stream 读取原始 delta
value_rank = 0 -> 从 escape stream 读取原始 value
```

因此可直接编码的 payload 数量为：

```text
delta 直接编码数量 <= 2^m - 1
value 直接编码数量 <= 2^n - 1
```

### RANK0/1/2/4/8/16/32

所有 RANK 方法都使用 32-bit `word_t` 作为基础 packed word。区别是每个 pair 使用多少 bit：

| 算法 | pair bits | 每个 32-bit word 编码 pair 数 |
| --- | ---: | ---: |
| `CSR-dtANS_RANK0` | 0 | 无 packed base；每个 pair 全 escape |
| `CSR-dtANS_RANK1` | 1 | 32 |
| `CSR-dtANS_RANK2` | 2 | 16 |
| `CSR-dtANS_RANK4` | 4 | 8 |
| `CSR-dtANS_RANK8` | 8 | 4 |
| `CSR-dtANS_RANK16` | 16 | 2 |
| `CSR-dtANS_RANK32` | 32 | 1 |

例如 `RANK32` 中，每个 32-bit word 只编码一个 pair：

```text
packed_word = value_rank | (delta_rank << n)
```

`RANK32` 的 base stream 压缩较弱，但 `m+n=32` 可提供较大的 rank 空间，通常能显著减少 escape。

### 解码表

RANK 有两张解码表：

```text
delta_decode_table[rank] -> 原始 col_delta
value_decode_table[rank] -> 原始 value
```

表大小不是固定 `2^bits`，而是：

```text
delta_table_entries = min(unique_delta_count, 2^m - 1) + 1
value_table_entries = min(unique_value_count, 2^n - 1) + 1
```

额外的 `+1` 是 rank 0 的 escape 保留位。

表先存放在 GPU global memory。kernel 启动前会判断两张表是否能放入 dynamic shared memory：

```text
table_shared_bytes =
    align(delta_table_entries * sizeof(index_t))
  + value_table_entries * sizeof(value_t)
```

如果能放下，则每个 block 启动时将表拷到 shared memory 并从 shared 查表；否则直接从 global memory 查表。

### Stream 布局

每个线程逻辑上对应一行，线程自己的 stream 为：

```text
row_length
packed_word_0
delta/value escape slots for word 0
packed_word_1
delta/value escape slots for word 1
...
```

最终存储时按 warp 交错：

```text
lane0 row_length, lane1 row_length, ..., lane31 row_length
lane0 packed0,    lane1 packed0,    ..., lane31 packed0
lane0 escapes,    lane1 escapes,    ...
```

这种布局让一线程一行的解码流在 warp 内更容易形成合并访存。

### 固定 chunk 并行 RANK

`CSR-dtANS_RANK_FIXED<bits>_W<n>` 是独立于旧 RANK stream 的新并行策略。命令示例：

```bash
./bin/32_0/benchmark "MM,/path/to/matrix.mtx" 3 CSR CSR-dtANS_RANK_FIXED8_W1 CSR-dtANS_RANK_FIXED8_W4
```

其中：

```text
bits = pair_bits in {1,2,4,8,16,32}
W<n> = 每个线程每次处理 n 个 32-bit packed word
```

旧 RANK 是：

```text
一个线程 = 一行
线程从 stream header 读取 row_length
线程循环直到该行所有 pair 处理完
```

固定 chunk RANK 是：

```text
CSR nnz 顺序被切成固定大小 chunk
一个 chunk = n 个 32-bit packed word
一个 CUDA 线程每次处理一个 chunk
chunk 可能从一行中间开始，也可能跨到后续行
每个 warp 保存一个 warp_start_rows[warp]，线程从该 warp 起始行短距离推进到自己的 chunk 起始 row
完整落在一个线程 chunk 内的行直接写回
同一行覆盖整个 chunk 时走 same-row fast path，跳过内部行边界检查
跨 chunk 的长行边界通过 warp 内同 row 聚合后 atomicAdd 累加
```

因此固定 chunk 格式不再把每个线程的动态 `work_count` 放在 stream 头部。
它和 dtANS/旧 RANK 一样使用一个 per-warp `stream` 输入：

```text
stream[warp]:
    一个 warp 的全部压缩数据

stream[warp] 的 base 段:
    固定大小 packed words，按 warp 交错连续存放
    布局为 word_id -> lane：
    word0_lane0, word0_lane1, ..., word0_lane31,
    word1_lane0, word1_lane1, ..., word1_lane31, ...

stream[warp] 的 escape 段:
    delta/value escape payload，按 warp 交错连续存放
    对每个 pair step：
    先写所有 delta escape lanes
    再按 value word 写所有 value escape lanes

csr_row_ptr:
    原始 CSR 行指针，用于判断线程 chunk 内什么时候换行

warp_start_rows:
    每个 warp 一个起始 row，用于替代每线程在 csr_row_ptr 上二分查找

stream offsets:
    stream[warp] 和 stream[warp + 1] 指针，定位每个 warp 的数据范围
```

每个线程 chunk 的起始 row 不单独保存。kernel 先读 `warp_start_rows[warp]`，
再根据该线程 chunk 的全局起始 nnz 在 `csr_row_ptr` 上向后推进。这样把原来的
每线程二分查找换成每 warp 一个元数据读加短距离线性推进。

每个 chunk 的 base 部分固定为：

```text
chunk_words = n
base words per chunk = n
pairs per chunk = n * (32 / pair_bits)
```

最后一个 chunk 不满时会在 base word 内 padding，kernel 通过全局 `nnz` 判断有效 pair 数。
如果 chunk 从一行中间开始，该 chunk 内第一个 delta 会重新以 `WORD_T_MAX` 为基准编码；
chunk 内跨行时也会重置列状态。这样每个线程可以独立解码，不依赖前一个线程的 `col`。

该策略的优点：

```text
线程每次处理固定数量 packed word，控制流更规则
长行可以由多个线程 chunk 并行处理
不需要在 stream 中保存每个线程的动态 work_count
same-row fast path 对长行内部 chunk 跳过换行判断
短行/跨行 chunk 保留边界路径，完整短行直接写回
长行跨 chunk 的尾部累加先做 warp 内同 row 聚合，减少 atomicAdd 次数
```

该策略的不足：

```text
同一行可能由多个线程贡献，需要 atomicAdd
需要 csr_row_ptr、per-warp stream 指针和 warp_start_rows 元数据，压缩率可能低于旧 RANK
chunk 起点重置 delta，行中间 chunk 的第一个 delta 更容易 escape
每个线程 chunk 开始时仍需从 warp_start_rows 推进到本线程起始 row，极短行很多时推进次数会增加
```

RANK 两种 kernel 的 decode table 进入 shared memory 时，都使用
`cooperative_groups::memcpy_async` 发起 block 协作异步拷贝，并在首次查表前
`cooperative_groups::wait`。

可以固定 `m`：

```text
CSR-dtANS_RANK_FIXED8_W4_M3
```

表示：

```text
pair_bits = 8
chunk_words = 4
m = delta_bits = 3
n = value_bits = 5
```

如果不指定 `_M`，则会自动枚举 `m=0..pair_bits`，优先选择估计 128B 访问次数最少的 bit split。
固定 chunk RANK 的 `base_128B_ops` 直接来自压缩后的 base 段布局：

```text
base_128B_ops = warp_count * chunk_words
```

其中一个 warp 对每个 `chunk_word` 读取 32 个连续 32-bit word，即一次 128B 合并读。
`escape_128B_ops` 按压缩时的实际 warp 交错顺序统计：对每个 pair step，只要该 warp
有任意 lane 需要 delta escape，就计一次 delta escape 128B 读；value escape 对
`VALUE_SIZE_WORDS` 个 value word 分别计数。这个口径比简单的
`ceil(total_escape_words / 32)` 更接近 kernel 的实际访存指令。

### m/n 自动调优

对指定 `pair_bits`，自动调优会枚举：

```text
m = 0..pair_bits
n = pair_bits - m
```

当前选择会穷举 `m = 0..pair_bits` 的所有切分。注意 delta 和 value 都是
按出现频率排序后的 rank 编码，不是按数值阈值编码，所以逃逸数为：

```text
escaped_delta = nnz - top_frequency_sum(delta, 2^m - 1)
escaped_value = nnz - top_frequency_sum(value, 2^n - 1)
```

配置选择使用两个口径：

```text
total_128B_est =
    header_128B_ops
  + base_128B_ops
  + escape_128B_ops
```

这个值只表示当前 warp 交错压缩流的 128B 访问估计，会继续输出到 summary/CSV。
实际选择使用更完整的 `model_score`：

```text
model_score =
    W_stream      * total_128B_est
  + W_x           * x_read_128B_ops
  + W_pair_slot   * pair_slot_ops
  + W_active_pair * active_pair_ops
  + W_escape_warp * escape_warp_ops
  + W_escape_evt  * escape_event_score
  + W_shared_copy * shared_copy_128B_ops
  + W_global_tbl  * global_table_lookup_128B_ops
  + W_shared_tbl  * shared_table_lookup_score
```

其中 base/escape 访问次数不是简单公式估计，而是按当前压缩布局逐 warp 统计：

```text
旧一线程一行 RANK:
base_128B_ops = sum_warp max_lane ceil(row_len_lane / pairs_per_word)

固定 chunk RANK:
base_128B_ops = warp_count * chunk_words
```

`x_read_128B_ops` 会按 warp 的每个处理位置统计 `x[col]` 落到多少个 128B cache line；
`pair_slot_ops` 统计 warp 实际执行的 pair 解码槽位；`active_pair_ops` 约等于 nnz。

旧 RANK 的 escape 按实际 warp 合并写出位置统计。固定 chunk RANK 的 escape 按
pair step 统计实际会触发的 warp escape 读次数，而不是只按 escape 总字数除以 32。
解码表大小按 kernel 中相同的 shared memory
布局计算；如果表能放进 shared，会计入每个 block 拷贝整张表的代价；如果不能放进
shared，会计入 global/L2 查表代价。tie breaker 依次考虑 `total_128B_est`、escape
warp 次数、escape 字节数、默认 bit split 距离和 delta bits。

## dtANS 的源头不足和瓶颈

这里讨论的是当前代码中的 `CSR-dtANS` 格式，不是 ANS 熵编码理论本身。ANS 理论上可以接近熵下界，但当前实现为了 GPU 上一线程一行、warp 合并访存和 shared memory 查表，引入了一些固定格式约束。这些约束会让实际压缩率和速度都低于理想熵编码。

### 每行 ANS 状态启动开销

dtANS 每行先写入 `row_length`。非空行还需要 3 个初始 encoded words 来保存 8 个 ANS table index 的打包状态：

```text
per-row header: 1 word
initial ANS state/index words: 3 words
```

之后每 4 个 `(delta,value)` pair 至少还有 1 个 mandatory word。因此对行长 `L > 0`，忽略 escape 时当前 dtANS 的 stream word 下界近似为：

```text
words_dtANS_min(L) =
    1 + 3 + floor((L - 1) / 4)
  = 3 + ceil(L / 4)
```

RANK8 对应每 4 个 pair 一个 base word，且同样有一个 row header：

```text
words_RANK8_min(L) =
    1 + ceil(L / 4)
```

所以短行时，dtANS 比 RANK8 多：

```text
2 words / nonempty row = 64 bits / nonempty row
```

例如 `L = 4`：

```text
dtANS lower bound: 4 words = 128 bits
RANK8 lower bound: 2 words = 64 bits
```

因此很多平均行长较短的稀疏矩阵上，dtANS 从格式下界就已经吃亏。

### 单个符号最小码长受 table 约束

当前 dtANS 使用：

```text
DECODING_TABLE_SIZE = 4096
MAX_RETURNED_DBASE  = 255
```

一个符号最多拿到 256 个 table slots。对 ANS table 而言，符号码长近似为：

```text
bits(symbol) = -log2(slots(symbol) / 4096)
```

因为：

```text
slots(symbol) <= 256
```

所以：

```text
bits(symbol) >= -log2(256 / 4096) = 4 bits
```

一个 `(delta,value)` pair 至少需要编码 delta 和 value 两个符号：

```text
bits_dtANS_pair >= 4 + 4 = 8 bits / pair
```

这意味着当矩阵中 delta/value 极度集中时，RANK2/RANK4 可能做到 2 或 4 bits/pair，而当前 dtANS 的非 escape pair 下界通常仍接近 8 bits/pair。

### 固定 4096 decoding table 开销

dtANS 固定保存三张 decoding table：

```text
delta_digit_base_payload_table: 4096 * sizeof(word_t)
value_digit_base_table:        4096 * sizeof(uint32_t)
value_payload_table:           4096 * sizeof(value_t)
```

在 `PRECISION=32` 时：

```text
table_dtANS = 4096 * (4 + 4 + 4) = 49152 bytes
```

在 `PRECISION=64` 时：

```text
table_dtANS = 4096 * (4 + 4 + 8) = 65536 bytes
```

RANK 的解码表是按实际 rank entries 保存：

```text
table_RANK =
    delta_table_entries * sizeof(index_t)
  + value_table_entries * sizeof(value_t)
```

如果 `m/n` 较小，RANK 表可能只有几十到几百字节。因此在小矩阵、中等矩阵或 value 高度重复的矩阵上，dtANS 固定表开销会明显降低压缩率。

### delta escape 约束

当前 dtANS 的 delta payload 有 `MAX_PAYLOAD = 65535` 限制。若：

```text
delta > 65535
```

该 delta 会被视作 infeasible，只能 escape 保存原始 delta。RANK 的 delta decode table 直接保存完整 `index_t`，所以如果一个很大的 delta 高频出现，RANK 仍然可以给它 rank，而 dtANS 仍可能被迫 escape。

这类矩阵会出现：

```text
dtANS: 高频大 delta 仍然 raw escape
RANK: 高频大 delta 可以进入 top-rank table
```

### 熵目标和最终字节数目标不完全一致

dtANS 构表主要优化 cross entropy 加 escape cost。这个目标有用，但它没有完全等价于最终存储字节数，因为最终格式还包含：

```text
per-row ANS state seed
固定 4096 decoding tables
warp 交错后的 32-bit word 粒度
row header 和 warp stream pointers
tail / escape payload
```

所以 dtANS 的“熵更优”不一定意味着最终 `size_bytes` 更小。

### dtANS kernel 速度瓶颈

dtANS kernel 中每个 block 都会把三张 4096 表拷到 dynamic shared memory。随后每 4 个 pair 需要执行：

```text
depack 8 个 table index
多次 shared table lookup
ANS returned digit/base 重构
escape 判断和 warp ballot/popc
delta/value payload load
x[col] gather
FMA
```

因此即使压缩流较短，kernel 也可能被以下因素限制：

```text
shared table copy
shared memory load 指令
ANS 状态重构整数运算
warp 内 escape 分支
x[col] 不规则 gather
较低 occupancy
```

这也是为什么数据缩减倍数不能直接换算成速度提升倍数。

## RANK 压缩率和速度的局限

RANK 的格式税比 dtANS 小，但它不是熵编码，所以也不会总是高压缩率或高速度。

### RANK 压缩率为什么不一定高

RANK 是 top-k 字典加固定 bit-pack：

```text
pair_bits = m + n
delta capacity = 2^m - 1
value capacity = 2^n - 1
```

超过容量的符号全部 escape。因此 RANK 的压缩大小近似为：

```text
RANK bits =
    pair_bits * nnz
  + raw_delta_bits * escaped_delta
  + raw_value_bits * escaped_value
  + row_header_bits
  + offset_bits
  + table_bits
  + word_padding_bits
```

其中 escape 统计为：

```text
escaped_delta = nnz - top_frequency_sum(delta, 2^m - 1)
escaped_value = nnz - top_frequency_sum(value, 2^n - 1)
```

如果 delta/value 分布长尾明显，或者 value 几乎都不重复，则 escape payload 会很大。RANK0 没有 base stream，但所有 payload 都走 escape；RANK1/2/4 的 base stream 很小，但容量太小，容易产生大量 escape；RANK16/32 容量大，但 base stream 变大。最终最优点通常是两者之间的折中。

另外，RANK 的 base stream 以 32-bit word 为单位。短行和不能整除 `pairs_per_word` 的行会产生 padding：

```text
base_words_per_row = ceil(row_len / pairs_per_word)
```

所以实际 base bits 常常大于：

```text
pair_bits * nnz
```

### RANK 速度为什么不一定快

RANK 减少的是矩阵静态存储和压缩 stream 读取，但 SpMV kernel 仍然必须做：

```text
x[col] gather
value * x[col]
row sum
result write
```

其中 `x[col]` gather 往往是不规则 global memory 访问，RANK 无法消除这部分流量。

同时 RANK 解码本身也有成本：

```text
packed word bit extract
delta/value rank 判断
decode table lookup
escape ballot/popc
stream_pos 动态推进
shared table 每 block 拷贝或 global table lookup
```

因此当：

```text
压缩率不够高
escape 较多
解码表较大
行长很短
x[col] gather 占主导
```

RANK 可能出现压缩率有提升但 kernel 速度没有明显提升，甚至变慢。

## 参数模型和配置选择

当前 RANK 自动选择不是只看压缩率，而是用压缩布局统计和 kernel 代价项构造 `model_score`。这个分数用于在候选配置之间排序，不是精确秒数。

`CSR-dtANS_RANK_ADAPTIVE` 是另一条实测型路径。它会实际 benchmark 两类候选：

```text
一线程一行:
    CSR_SIMPLE_ROW
    CSR-dtANS_RANK0/1/2/4/8/16/32

一线程固定元素:
    CSR_SIMPLE_FIXED1/2/4/8/16/32
    CSR-dtANS_RANK_FIXED1/2/4/8/16/32_W1/2/3/4
```

然后先得到 row 类和 fixed 类各自最优，再在两类最优之间选择 kernel 时间更短的配置。
这种方式调优开销更大，但最接近当前 GPU 和当前矩阵上的真实表现。

当前模型为：

```text
model_score =
    W_stream      * total_128B_est
  + W_x           * x_read_128B_ops
  + W_pair_slot   * pair_slot_ops
  + W_active_pair * active_pair_ops
  + W_escape_warp * escape_warp_ops
  + W_escape_evt  * escape_event_score
  + W_shared_copy * shared_copy_128B_ops
  + W_global_tbl  * global_table_lookup_128B_ops
  + W_shared_tbl  * shared_table_lookup_score
```

其中：

```text
total_128B_est =
    header_128B_ops
  + base_128B_ops
  + escape_128B_ops
```

各项含义：

```text
header_128B_ops:
    warp 读取 row length/header 的合并访存估计

base_128B_ops:
    packed base stream 的合并访存估计

escape_warp_ops:
    delta/value escape 的 warp 合并读取次数

x_read_128B_ops:
    每个 warp 处理同一 element 位置时，`x[col]` 访问落到的唯一 128B cache line 数

pair_slot_ops:
    warp 实际执行的 pair 解码槽位，反映行长不均衡造成的空转

active_pair_ops:
    实际有效 `(delta,value)` pair 数，通常等于 nnz

escape_event_score:
    escape payload 数，64-bit value 下一个 value escape 会按多个 32-bit word 计入

shared_copy_128B_ops:
    解码表放进 shared 时，每个 block 拷贝表的估计访问次数

global_table_lookup_128B_ops:
    解码表放不进 shared 时，从 global/L2 查表的估计访问次数

shared_table_lookup_score:
    解码表放进 shared 后，shared lookup 指令本身的轻量惩罚
```

### 可校准参数模型

如果需要在大量矩阵上微调，可以直接用环境变量覆盖当前权重：

```text
CSR_DTANS_MODEL_STREAM_128B_W
CSR_DTANS_MODEL_X_128B_W
CSR_DTANS_MODEL_RANK_PAIR_SLOT_W
CSR_DTANS_MODEL_RANK_ACTIVE_PAIR_W
CSR_DTANS_MODEL_CSR_PAIR_SLOT_W
CSR_DTANS_MODEL_CSR_ACTIVE_PAIR_W
CSR_DTANS_MODEL_ESCAPE_WARP_EXTRA_W
CSR_DTANS_MODEL_ESCAPE_EVENT_W
CSR_DTANS_MODEL_SHARED_COPY_128B_W
CSR_DTANS_MODEL_GLOBAL_TABLE_128B_W
CSR_DTANS_MODEL_SHARED_LOOKUP_W
```

默认权重为：

```text
stream_128B          = 1000
x_128B               = 1300
rank_pair_slot       = 28
rank_active_pair     = 8
csr_pair_slot        = 6
csr_active_pair      = 4
escape_warp_extra    = 2200
escape_event         = 18
shared_copy_128B     = 1800
global_table_128B    = 9000
shared_lookup        = 120
```

大批量微调时，可以把日志中的 features 作为 `X`，实际 `kernel_avg_ms` 作为 `y`，做非负线性回归：

```text
minimize || X * theta - y ||^2
subject to theta >= 0
```

微调方式：

```text
1. 对大量矩阵保存每个候选配置的 features
2. 保存对应 kernel_avg_ms
3. 做非负线性回归
4. 用拟合出的 theta 通过环境变量传给 benchmark
```

使用非负约束是因为这些 features 都是代价项，增加它们通常不应让 kernel 更快。

### 相比传统建模方法的优势和不足

传统方法常见做法是只看：

```text
compressed size
escape bytes
base stream words
```

这类模型简单，但容易误判。因为 kernel 时间不只由压缩率决定，还受 shared table copy、global table lookup、escape 分支、warp 合并程度和 `x[col]` gather 影响。

当前参数模型的优势：

```text
直接使用当前压缩布局的 warp 级统计
能区分 base、delta escape、value escape
能惩罚每 block shared table copy
能惩罚 table 放不进 shared 后的 global lookup
候选空间小，穷举成本低
模型可解释，方便根据日志定位瓶颈
无需逐个候选启动 kernel 实测
```

当前参数模型的不足：

```text
权重仍是经验值，跨 GPU 可能需要校准
没有精确建模 occupancy、L2 命中率和 memory coalescing 细节
没有精确建模 x[col] gather 的缓存复用
没有精确建模寄存器压力和指令流水
只适合作为配置选择排序，不应解释为绝对时间预测
```

### 相比神经网络模型选择的优势和不足

神经网络模型可以学习复杂非线性关系，但在这个问题上配置空间很小：

```text
pair_bits in {0,1,2,4,8,16,32}
m = 0..pair_bits
候选总数 = 70
```

因此直接穷举候选并计算确定性 features 更自然。

参数模型相比神经网络的优势：

```text
不需要大量训练数据
不会出现训练/测试矩阵分布不一致导致的不可解释失效
结果可解释，每个代价项都对应 kernel 中的具体行为
部署简单，只需要几个 theta 参数
新增 GPU 时可以用少量数据重新拟合
调试方便，可以从日志直接看出是 escape、table copy 还是 lookup 导致慢
```

参数模型相比神经网络的不足：

```text
表达能力较弱，无法自动学习复杂非线性交互
需要人工设计 features
默认参数可能不是所有 GPU/矩阵集合的最优
如果未来格式变化，features 和权重需要手动更新
```

如果以后积累了大量跨 GPU、跨矩阵族的 benchmark 数据，可以考虑用机器学习做二阶段选择：

```text
第一阶段: 参数模型筛掉明显差的候选
第二阶段: 小模型或校准模型在少量候选中细选
```

但在当前格式和候选规模下，确定性参数模型更稳、更容易解释，也更适合快速迭代算法设计。

## 计时口径

summary 中：

```text
kernel_total_s
kernel_avg_ms
speedup_vs_CSR
```

只统计最终 SpMV kernel 时间。实现使用 CUDA event：

```text
1 次 warmup，不计时
cudaEventRecord(start)
measured_runs 次 kernel
cudaEventRecord(stop)
cudaEventElapsedTime
```

不计入：

```text
矩阵加载
压缩
H2D/D2H copy
cudaMalloc/cudaFree
cuSPARSE bufferSize
cuSPARSE temp buffer allocation
CPU baseline
```

dtANS/RANK 的 kernel 时间包含：

```text
decompression + SpMV
```

如果 RANK 解码表被拷入 shared memory，该拷贝发生在 kernel 内部，因此会计入 kernel 时间。

## 压缩率口径

summary 中：

```text
compression_vs_CSR = CSR size_bytes / algorithm size_bytes
```

`compression_vs_CSR > 1` 表示比 CSR 更小。

压缩率对比的是 cuSPARSE CSR 的矩阵静态存储大小，不是 COO。

不计入：

```text
input vector x
output vector y
scratch result buffer
cuSPARSE temporary buffer
host-side construction buffers
```

RANK 的矩阵大小为：

```text
RANK bytes = compressed stream bytes
           + warp stream pointer bytes
           + delta decode table bytes
           + value decode table bytes
```

dtANS 的矩阵大小为：

```text
dtANS bytes = compressed stream bytes
            + warp stream pointer bytes
            + decoding table bytes
```

## 结果 CSV 和分析脚本

目录模式会递归查找 `.mtx` 文件，并输出：

```text
每个 mtx 同目录: <matrix_stem>_benchmark_results.csv
当前命令目录: all_mtx_benchmark_results.csv
```

可使用分析脚本生成速度图和压缩率分析：

```bash
python3 reproduce/analyze_benchmark_csv.py /path/to/all_mtx_benchmark_results.csv
```

输出包括：

```text
*_speedup_boxplot.svg
*_speedup_vs_compression.svg
*_algorithm_summary.csv
*_analysis.txt
```
