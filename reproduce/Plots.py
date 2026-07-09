from matplotlib import pyplot as plt
import seaborn as sns
from labellines import labelLines
from math import log2
import pandas as pd

from reproduce.Data import relative, absolute

def relative_plot(x_A, x_B, y_A, y_B, x_label, y_label, nnz_per_row, file, size=lambda hash: 3):
    width = 6.4
    height = 6
    x_scale = height / width

    data_x, data_y, hashes = relative((x_A, x_B), (y_A, y_B))

    data_x = [x if x < 2.0 else 2.05 for x in data_x]
    data_y = [y if y < 2.0 else 2.05 for y in data_y]

    data_hue = [nnz_per_row[hash] for hash in hashes]
    data_sizes = [size(hash) for hash in hashes]

    bins = [i / 10 for i in range(21)] + [2.1]

    cmap = 'rainbow'
    norm = plt.Normalize(0, 60)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    g = sns.JointGrid(x=data_x, y=data_y, xlim=(0, 2.1), ylim=(0, 2.1), ratio=3)
    gs = g.ax_joint.get_subplotspec().get_gridspec()
    gs.update(left=0.125*x_scale, right=0.875*x_scale, bottom=0.125, top=0.875)
    g.figure.set_size_inches(width, height)
    g.plot_joint(sns.scatterplot, hue=data_hue,  palette=cmap, edgecolors='none', s=data_sizes, legend=False, hue_norm=norm)
    g.set_axis_labels(x_label, y_label)
    g.plot_marginals(sns.histplot, stat="probability", bins=bins)

    g.ax_marg_x.set_ylim(0, 1)
    g.ax_marg_y.set_xlim(0, 1)
    g.ax_joint.set_xticks([0, 0.5, 1, 1.5, 2.05])
    g.ax_joint.set_xticklabels(["0.0", "0.5", "1.0", "1.5", ">2.0"])
    g.ax_joint.set_yticks([0, 0.5, 1, 1.5, 2.05])
    g.ax_joint.set_yticklabels(["0.0", "0.5", "1.0", "1.5", ">2.0"])

    g.ax_joint.set_aspect('equal', adjustable='box')

    pos_joint_ax = g.ax_joint.get_position()
    pos_marg_y_ax = g.ax_marg_y.get_position()

    cbar = plt.colorbar(sm, ax = g.ax_marg_y)
    cbar.set_ticks([0, 10, 20, 30, 40, 50, 60])
    cbar.ax.set_yticklabels([f"{int(tick)}+" if int(tick) == 60 else f"{int(tick)}" for tick in cbar.get_ticks()])
    cbar.set_label('Average number of nonzeros per row')

    g.ax_marg_y.set_position([pos_marg_y_ax.x0, pos_marg_y_ax.y0, pos_marg_y_ax.width, pos_joint_ax.height])
    cbar.ax.set_position([pos_marg_y_ax.x0 + pos_marg_y_ax.width + 0.02*x_scale, pos_marg_y_ax.y0, pos_marg_y_ax.width*2, pos_joint_ax.height])
    
    g.figure.set_layout_engine('none')
    plt.savefig(file)

def size_plot(x_sizes, y_sizes, x_label, y_label, nnz_per_row, VRAM, coding_table_size, file, size=lambda hash: 3):
    data_x, data_y, hashes = absolute(x_sizes, y_sizes)

    data_hue = [nnz_per_row[hash] for hash in hashes]
    data_sizes = [size(hash) for hash in hashes]

    lims = [min(min(data_x), min(data_y)), max(max(data_x), max(data_y))]
    view = [lims[0] / 2, lims[1] * 2]

    cmap = 'rainbow'
    norm = plt.Normalize(0, 60)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    fig, ax = plt.subplots()
    cmap = 'rainbow'

    sns.scatterplot(ax=ax, x=data_x, y=data_y, hue=data_hue, palette=cmap, edgecolors='none', s=data_sizes, legend=False, hue_norm=norm)
    
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_ticks([0, 10, 20, 30, 40, 50, 60])
    cbar.ax.set_yticklabels([f"{int(tick)}+" if int(tick) == 60 else f"{int(tick)}" for tick in cbar.get_ticks()])
    cbar.set_label('Average number of nonzeros per row')

    sns.lineplot(ax=ax, x=view, y=[2 * x for x in view], linestyle=':', color='black', legend=False, label=r'$2\times$')
    sns.lineplot(ax=ax, x=view, y=view, linestyle='-', color='black', legend=False, label=r'$1\times$', linewidth=2)
    sns.lineplot(ax=ax, x=view, y=[0.1 * x for x in view], linestyle=':', color='black', legend=False, label=r'$0.1\times$')
    lines = plt.gca().get_lines()
    base = 0.9 * lims[0]
    labelLines(lines[0:3], align=True, fontsize=8, xvals=[base, 4 * base, 20 * base], horizontalalignment='left')

    plt.axvline(x=VRAM, linestyle=':', color='black', linewidth=1)
    plt.axhline(y=VRAM, linestyle=':', color='black', linewidth=1)
    plt.text(VRAM * 0.90, coding_table_size, f"GPU RAM ({VRAM/(1024**3):.2f} GB)", color='black',
            rotation=270, fontsize=10, verticalalignment='bottom', horizontalalignment='right')

    plt.text(10 * coding_table_size, VRAM * 0.90, f"GPU RAM ({VRAM/(1024**3):.2f} GB)", color='black',
            rotation=0, fontsize=10, verticalalignment='top', horizontalalignment='left')
    
    plt.axhline(y=coding_table_size, linestyle=':', color='black', linewidth=1)
    plt.text(10 * coding_table_size, 0.90 * coding_table_size, f"Coding tables ({coding_table_size//1024} KB)", color='black',
            rotation=0, fontsize=10, verticalalignment='top', horizontalalignment='left')


    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(view)
    ax.set_ylim(view)

    # Set equal aspect ratio so that one unit in x is equal to one unit in y
    ax.set_aspect('equal', adjustable='box')

    ax.set_xlabel(f"{x_label} [bytes]")
    ax.set_ylabel(f"{y_label} [bytes]")

    ax.tick_params(labelsize=12)

    plt.savefig(file)
