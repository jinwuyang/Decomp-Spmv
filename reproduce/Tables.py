from math import log2
import pandas as pd

from reproduce.Data import relative

def success_table(metric_A, metric_B,  xbins, ybins, nnz, nnz_per_row, file):
    data_metric, hashes = relative((metric_A, metric_B))
    data_metric = [data < 1.0 for data in data_metric]
    data_nnz = [log2(nnz[hash]) for hash in hashes]
    data_nnz_per_row = [nnz_per_row[hash] for hash in hashes]

    # example data
    df = pd.DataFrame({
        "x": data_nnz,
        "y": data_nnz_per_row,
        "success": data_metric
    })

    xbins = [0] + xbins + [float('inf')]
    ybins = [0] + ybins + [float('inf')]

    # bin + aggregate
    binned = (
        df
        .assign(
            x_bin=pd.cut(df.x, xbins),
            y_bin=pd.cut(df.y, ybins)
        )
        .groupby(["y_bin", "x_bin"])["success"]
    )


    mean = binned.mean().unstack()
    count = binned.count().unstack()
    success_sum = binned.sum().unstack()

    def bin2_to_str(bin):
        if bin.right == float('inf'):
            return f"$>2^{{{int(bin.left)}}}$"
        else:
            return f"$\\leq 2^{{{int(bin.right)}}}$"
    def bin_to_str(bin):
        if bin.right == float('inf'):
            return f"$>{int(bin.left)}$"
        else:
            return f"$\\leq {int(bin.right)}$"
    res = f"\\begin{{tabular}}{{@{{}}l{'l'*len(mean.columns)}@{{}}}}\n"
    res += "\\toprule"
    res += f"& \\multicolumn{{{len(mean.columns)}}}{{c}}{{\\em total number of nonzeros in matrix}}\\\\\n"
    res += f"\\cmidrule{{2-{len(mean.columns)+1}}}\n"
    res += "\\em annzpr & " + " & ".join([bin2_to_str(x_bin) for x_bin in mean.columns]) + " \\\\\n"
    res += "\\midrule\n"
    for y_bin in mean.index:
        res += bin_to_str(y_bin) + " & " + " & ".join([f"${success_sum[col][y_bin]:.0f}/{count[col][y_bin]:.0f}{f'={int(mean[col][y_bin])}' if mean[col][y_bin] in {0, 1} else f'\\approx{mean[col][y_bin]:.2f}'}$" for col in mean.columns]) + " \\\\\n"
    res += "\\bottomrule\n"
    res += "\\end{tabular}"
    
    with open(file, "w") as f:
        f.write(res)
