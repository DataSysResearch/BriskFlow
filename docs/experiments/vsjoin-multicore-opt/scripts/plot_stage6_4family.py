import json
import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

DATA_PATH = r"C:\Users\Pc\.gemini\antigravity\brain\c562bbab-5672-4461-bb2a-d5b392616806\scratch\stage6_data\stage6_4family_summary.json"
OUT_DIR = r"C:\Users\Pc\.gemini\antigravity\brain\c562bbab-5672-4461-bb2a-d5b392616806\figures"
os.makedirs(OUT_DIR, exist_ok=True)

with open(DATA_PATH, "r", encoding="utf-8-sig") as f:
    rows = json.load(f)

by_tag = {r["tag"]: r for r in rows}

# Unified academic colorblind-friendly palette for the 4 architectural families
STYLE = {
    "shared_bf":     {"label": "Shared-BF",           "color": "#7F8C8D", "ls": "--", "marker": "s", "lw": 1.6, "family": "Shared"},
    "shared_ivf":    {"label": "Shared-IVF",          "color": "#3498DB", "ls": "--", "marker": "^", "lw": 1.8, "family": "Shared"},
    "shared_hnsw":   {"label": "Shared-HNSW",         "color": "#2980B9", "ls": ":",  "marker": "v", "lw": 1.8, "family": "Shared"},
    "cluster_exact": {"label": "ClusterJoin (Exact)", "color": "#8E44AD", "ls": "-.", "marker": "D", "lw": 1.8, "family": "Partitioned"},
    "cluster_k2":    {"label": "ClusterJoin (Top-2)", "color": "#E67E22", "ls": "-.", "marker": "P", "lw": 2.0, "family": "Partitioned"},
    "s3j":           {"label": "S3J (DEBS'23)",       "color": "#C0392B", "ls": ":",  "marker": "X", "lw": 1.9, "family": "Adaptive-Part"},
    "vs_bf_pdx":     {"label": "VSJoin-PDX (L1)",     "color": "#27AE60", "ls": "-",  "marker": "o", "lw": 2.2, "family": "VSJoin"},
    "vs_bf_ivfq":    {"label": "VSJoin-IVF-PDX (L2)", "color": "#16A085", "ls": "-",  "marker": "*", "lw": 2.4, "family": "VSJoin"},
    "vs_adaptive":   {"label": "VSJoin-Adaptive",     "color": "#0B5345", "ls": "-",  "marker": "h", "lw": 2.6, "family": "VSJoin"},
}

METHOD_ORDER = [
    "shared_bf", "shared_ivf", "shared_hnsw",
    "cluster_exact", "cluster_k2", "s3j",
    "vs_bf_pdx", "vs_bf_ivfq", "vs_adaptive",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

def save_fig(fig, name):
    png_path = os.path.join(OUT_DIR, f"{name}.png")
    pdf_path = os.path.join(OUT_DIR, f"{name}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {png_path} & .pdf")

# =====================================================================
# FIG 7: 4-Family Overview (3 panels)
# (a) Window Size Crossover (SIFT-12K, P=16, W=1K..12K)
# (b) Large Window 24K Active (SIFT-25K, P=32) Throughput & Recall
# (c) Real 384D NVD Vulnerability Stream (real3000 P=32 & real9000 P=32)
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

# Panel (a): Window Size Crossover
ax = axes[0]
windows = [1000, 3000, 6000, 12000]
x_pos = np.arange(len(windows))
for m in METHOD_ORDER:
    st = STYLE[m]
    ys = [by_tag[f"S1_w{w}_{m}"]["tput"] / 1000.0 for w in windows]
    ax.plot(x_pos, ys, label=st["label"], color=st["color"],
            linestyle=st["ls"], marker=st["marker"], linewidth=st["lw"], markersize=6)
ax.set_xticks(x_pos)
ax.set_xticklabels(["1K", "3K", "6K", "12K"])
ax.set_xlabel("Per-Side Window Size W (records)")
ax.set_ylabel("Throughput (K rec/s)")
ax.set_title("(a) Window Size Crossover (SIFT-12K, P=16)")
ax.set_ylim(0, 375)
ax.annotate("10.9x vs Shared-BF\n6.8x vs S3J\n5.1x vs LF-CJ (R=100%)",
            xy=(2, by_tag["S1_w6000_vs_adaptive"]["tput"]/1000.0),
            xytext=(1.65, 245),
            arrowprops=dict(arrowstyle="->", color="#0B5345", lw=1.2),
            fontsize=7.7, fontweight="bold", color="#0B5345",
            bbox=dict(boxstyle="round,pad=0.25", fc="#E8F8F5", ec="#0B5345", lw=0.8))

# Panel (b): Large Window 24K Active (SIFT-25K, P=32) Horizontal Bar + Recall
ax = axes[1]
y_pos = np.arange(len(METHOD_ORDER))
tputs = [by_tag[f"S2_sift25k_w12k_P32_{m}"]["tput"] / 1000.0 for m in METHOD_ORDER]
recalls = [by_tag[f"S2_sift25k_w12k_P32_{m}"]["recall"] for m in METHOD_ORDER]
colors = [STYLE[m]["color"] for m in METHOD_ORDER]
labels = [STYLE[m]["label"] for m in METHOD_ORDER]
bars = ax.barh(y_pos, tputs, color=colors, edgecolor="#222222", linewidth=0.5, height=0.68)
ax.set_yticks(y_pos)
ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xlabel("Throughput (K rec/s)")
ax.set_title("(b) Large Window 24K Active (SIFT-25K, P=32)")
ax.set_xlim(0, 215)
for i, (tp, rc) in enumerate(zip(tputs, recalls)):
    rc_txt = f"R={rc:.1f}%" if rc < 99.95 else "R=100%"
    color_txt = "#B03A2E" if rc < 95.0 else "#1B2631"
    weight = "bold" if (m_is_vs := METHOD_ORDER[i].startswith("vs_")) or rc < 95.0 else "normal"
    ax.text(tp + 2.5, i, f"{tp:.1f}K  ({rc_txt})", va="center", fontsize=7.8,
            color=color_txt, fontweight=weight)

# Panel (c): High-Dim 384D NVD Real Streams (real3000 P=32 & real9000 P=32)
ax = axes[2]
sel_methods = ["shared_bf", "shared_ivf", "shared_hnsw", "cluster_exact", "cluster_k2", "s3j", "vs_bf_pdx", "vs_bf_ivfq", "vs_adaptive"]
x = np.arange(len(sel_methods))
w_bar = 0.38
r3k = [by_tag[f"S6_real3k_P32_{m}"]["tput"] / 1000.0 for m in sel_methods]
r9k = [by_tag[f"S6_real9k_P32_{m}"]["tput"] / 1000.0 for m in sel_methods]
r3k_rec = [by_tag[f"S6_real3k_P32_{m}"]["recall"] for m in sel_methods]
r9k_rec = [by_tag[f"S6_real9k_P32_{m}"]["recall"] for m in sel_methods]

b1 = ax.bar(x - w_bar/2, r3k, width=w_bar, label="NVD real3000 (384D, P=32)", color="#2E86C1", edgecolor="#222", lw=0.5)
b2 = ax.bar(x + w_bar/2, r9k, width=w_bar, label="NVD real9000 (384D, P=32)", color="#1ABC9C", edgecolor="#222", lw=0.5)
ax.set_xticks(x)
short_names = ["S-BF", "S-IVF", "S-HNSW", "CJ-Ex", "CJ-k2", "S3J", "VS-PDX", "VS-IVFQ", "VS-Adp"]
ax.set_xticklabels(short_names, rotation=30, ha="right")
ax.set_ylabel("Throughput (K rec/s)")
ax.set_title("(c) 384D Real NVD Vulnerability Streams (P=32)")
ax.set_ylim(0, 108)
ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)
# Highlight CJ-k2 recall drop cleanly
ax.annotate("R=84.5% / 85.7%\n(severe loss)",
            xy=(4 - w_bar/2, r3k[4]),
            xytext=(3.5, 86.0),
            arrowprops=dict(arrowstyle="->", color="#B03A2E", lw=1.1),
            fontsize=7.4, fontweight="bold", color="#B03A2E",
            bbox=dict(boxstyle="round,pad=0.2", fc="#FDEDEC", ec="#B03A2E", lw=0.7))
ax.annotate("R=100%", xy=(6 - w_bar/2, r3k[6]), xytext=(6 - w_bar/2, r3k[6] + 3.0),
            ha="center", fontsize=7.3, fontweight="bold", color="#0B5345")
ax.annotate("97.5%", xy=(7 + w_bar/2, r9k[7]), xytext=(7 + w_bar/2 + 0.05, r9k[7] + 3.0),
            ha="center", fontsize=7.2, fontweight="bold", color="#0E6251")

# Shared legend across top for panel (a)
handles, leg_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, leg_labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.09), frameon=True, framealpha=0.95)
fig.tight_layout()
save_fig(fig, "fig7_4family_overview")


# =====================================================================
# FIG 8: Skew+Concept-Drift, Long-Stream Churn, and Multicore Scaling
# (a) Suite 4: Skew + Concept Drift (skew_drift12k, W=6K, P=16)
# (b) Suite 3: Long-Stream High-Churn (SIFT-25K, W=3K, 8+ rollovers, P=32)
# (c) Suite 5: Multicore Scaling P=1..32 (SIFT-12K, W=6K)
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

# Panel (a): Skew + Concept Drift
ax = axes[0]
y_pos = np.arange(len(METHOD_ORDER))
s4_tp = [by_tag[f"S4_skew_P16_{m}"]["tput"] / 1000.0 for m in METHOD_ORDER]
s4_p99 = [by_tag[f"S4_skew_P16_{m}"]["p99_ms"] for m in METHOD_ORDER]
s4_rc = [by_tag[f"S4_skew_P16_{m}"]["recall"] for m in METHOD_ORDER]
ax.barh(y_pos, s4_tp, color=[STYLE[m]["color"] for m in METHOD_ORDER], edgecolor="#222", lw=0.5, height=0.68)
ax.set_yticks(y_pos)
ax.set_yticklabels([STYLE[m]["label"] for m in METHOD_ORDER])
ax.invert_yaxis()
ax.set_xlabel("Throughput (K rec/s)")
ax.set_title("(a) Skew + Concept-Drift Hotspot (W=6K, P=16)")
ax.set_xlim(0, 195)
for i, (tp, p99, rc) in enumerate(zip(s4_tp, s4_p99, s4_rc)):
    weight = "bold" if METHOD_ORDER[i].startswith("vs_") else "normal"
    ax.text(tp + 2.2, i, f"{tp:.1f}K  (p99={p99:.1f}ms)", va="center", fontsize=7.6, fontweight=weight)
ax.annotate("Partition skew collapses\nCJ-k2 to 26.4K (-2.5x)",
            xy=(s4_tp[4], 3.7), xytext=(98, 2.3),
            arrowprops=dict(arrowstyle="->", color="#B03A2E", lw=1.1, connectionstyle="arc3,rad=0.15"),
            fontsize=7.6, fontweight="bold", color="#B03A2E",
            bbox=dict(boxstyle="round,pad=0.24", fc="#FDEDEC", ec="#B03A2E", lw=0.7))

# Panel (b): Long-Stream High-Churn (8+ rollovers, P=32)
ax = axes[1]
s3_tp = [by_tag[f"S3_churn_P32_{m}"]["tput"] / 1000.0 for m in METHOD_ORDER]
s3_rc = [by_tag[f"S3_churn_P32_{m}"]["recall"] for m in METHOD_ORDER]
s3_p99 = [by_tag[f"S3_churn_P32_{m}"]["p99_ms"] for m in METHOD_ORDER]
ax.barh(y_pos, s3_tp, color=[STYLE[m]["color"] for m in METHOD_ORDER], edgecolor="#222", lw=0.5, height=0.68)
ax.set_yticks(y_pos)
ax.set_yticklabels(["" for _ in METHOD_ORDER])
ax.invert_yaxis()
ax.set_xlabel("Throughput (K rec/s)")
ax.set_title("(b) Long-Stream Churn (8+ Rollovers, P=32)")
ax.set_xlim(0, 320)
for i, (tp, rc, p99) in enumerate(zip(s3_tp, s3_rc, s3_p99)):
    rc_txt = f"R={rc:.1f}%" if rc < 99.95 else "R=100%"
    col = "#B03A2E" if rc < 95.0 else "#1B2631"
    weight = "bold" if METHOD_ORDER[i].startswith("vs_") or rc < 95.0 else "normal"
    ax.text(tp + 3.5, i, f"{tp:.1f}K ({rc_txt}, {p99:.1f}ms)", va="center", fontsize=7.5, color=col, fontweight=weight)

# Panel (c): Multicore Scaling P=1..32 (SIFT-12K, W=6K)
ax = axes[2]
ps = [1, 4, 8, 16, 32]
for m in METHOD_ORDER:
    st = STYLE[m]
    ys = [by_tag[f"S5_P{p}_{m}"]["tput"] / 1000.0 for p in ps]
    ax.plot(ps, ys, label=st["label"], color=st["color"],
            linestyle=st["ls"], marker=st["marker"], linewidth=st["lw"], markersize=5.8)
ax.set_xticks(ps)
ax.set_xlabel("Parallelism P (worker threads)")
ax.set_ylabel("Throughput (K rec/s)")
ax.set_title("(c) Multicore Scaling P=1..32 (SIFT-12K, W=6K)")
ax.set_ylim(0, 225)
ax.annotate("193.9K/s (R=100%)\n7.6x vs S3J / 3.8x vs LF-CJ",
            xy=(32, by_tag["S5_P32_vs_bf_ivfq"]["tput"]/1000.0),
            xytext=(12.5, 198),
            arrowprops=dict(arrowstyle="->", color="#16A085", lw=1.2),
            fontsize=7.6, fontweight="bold", color="#0E6251",
            bbox=dict(boxstyle="round,pad=0.22", fc="#E8F8F5", ec="#16A085", lw=0.8))
ax.annotate("CJ-k2 R drops:\n97.2% -> 90.3%",
            xy=(32, by_tag["S5_P32_cluster_k2"]["tput"]/1000.0),
            xytext=(19.0, 118),
            arrowprops=dict(arrowstyle="->", color="#D35400", lw=1.1),
            fontsize=7.6, fontweight="bold", color="#BA4A00",
            bbox=dict(boxstyle="round,pad=0.2", fc="#FEF5E7", ec="#E67E22", lw=0.7))

handles, leg_labels = axes[2].get_legend_handles_labels()
fig.legend(handles, leg_labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.09), frameon=True, framealpha=0.95)
fig.tight_layout()
save_fig(fig, "fig8_4family_skew_churn_scaling")


# =====================================================================
# FIG 9: Recall-Throughput Pareto + Synchronization Bottleneck Breakdown
# (a) Recall vs Throughput Pareto on SIFT-25K (24K active, P=32) & NVD real9000 (384D, P=32)
# (b) Lock/Snapshot Contention Breakdown (ins + snap time, log scale) at P=32
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7))

# Panel (a): Pareto Frontier on SIFT-25K W=12K P=32
ax = axes[0]
for m in METHOD_ORDER:
    r = by_tag[f"S2_sift25k_w12k_P32_{m}"]
    st = STYLE[m]
    x_rc = r["recall"]
    y_tp = r["tput"] / 1000.0
    ax.scatter(x_rc, y_tp, color=st["color"], marker=st["marker"], s=110, edgecolor="#222", lw=0.7, zorder=4, label=st["label"])
# Custom non-overlapping label positions with subtle leader lines
offsets = {
    "shared_bf":     (-3.6, -4.5),
    "s3j":           (-3.4, 4.5),
    "cluster_exact": (-4.1, 13.0),
    "shared_hnsw":   (-3.6, 5.0),
    "shared_ivf":    (-3.2, 10.5),
    "cluster_k2":    (0.4, 6.0),
    "vs_bf_pdx":     (-3.8, -2.0),
    "vs_adaptive":   (-3.8, -2.5),
    "vs_bf_ivfq":    (-4.2, -2.5),
}
for m in METHOD_ORDER:
    r = by_tag[f"S2_sift25k_w12k_P32_{m}"]
    dx, dy = offsets[m]
    arrow = dict(arrowstyle="-", color="#95A5A6", lw=0.7) if m in ("shared_bf", "s3j", "cluster_exact") else None
    ax.annotate(STYLE[m]["label"],
                xy=(r["recall"], r["tput"]/1000.0),
                xytext=(r["recall"] + dx, r["tput"]/1000.0 + dy),
                arrowprops=arrow,
                fontsize=7.8, fontweight="bold" if m.startswith("vs_") else "normal",
                color=STYLE[m]["color"] if m.startswith("vs_") else "#2C3E50")
ax.set_xlabel("Recall vs Float64 Exact Oracle (%)")
ax.set_ylabel("Throughput (K rec/s)")
ax.set_title("(a) Accuracy-Throughput Pareto (SIFT-25K, 24K Active, P=32)")
ax.set_xlim(89.5, 100.8)
ax.set_ylim(0, 172)
ax.axvline(99.5, color="#16A085", ls=":", lw=1.0, alpha=0.6)
ax.text(99.35, 162, "Near-Exact Zone (>99.5%)", ha="right", fontsize=7.6, color="#0E6251", style="italic")

# Panel (b): Cumulative Worker Synchronization Overhead (Insert + Snapshot ms, log scale) on SIFT-25K P=32
ax = axes[1]
x = np.arange(len(METHOD_ORDER))
ins_ms = [max(by_tag[f"S2_sift25k_w12k_P32_{m}"]["ins_ms"], 1.0) for m in METHOD_ORDER]
snap_ms = [max(by_tag[f"S2_sift25k_w12k_P32_{m}"]["snap_ms"], 0.1) for m in METHOD_ORDER]
tot_sync = [by_tag[f"S2_sift25k_w12k_P32_{m}"]["ins_ms"] + by_tag[f"S2_sift25k_w12k_P32_{m}"]["snap_ms"] for m in METHOD_ORDER]

ax.bar(x - 0.19, ins_ms, width=0.36, label="Cumulative Insert + Lock Time (ms)", color="#E74C3C", edgecolor="#222", lw=0.5)
ax.bar(x + 0.19, snap_ms, width=0.36, label="Cumulative Snapshot / Probe-Lock Time (ms)", color="#34495E", edgecolor="#222", lw=0.5)
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(short_names, rotation=30, ha="right")
ax.set_ylabel("Cumulative 32-Thread Time (ms, log scale)")
ax.set_title("(b) Synchronization Overhead Across 4 Families (P=32)")
ax.set_ylim(10, 80000)
ax.legend(loc="upper right", frameon=True, framealpha=0.92)
ax.annotate("Shared-BF:\n19.7s lock wait", xy=(0 + 0.19, snap_ms[0]), xytext=(0.4, 32000),
            arrowprops=dict(arrowstyle="->", color="#34495E", lw=1.0), fontsize=7.6, fontweight="bold")
ax.annotate("All Partitioned & VSJoin:\nLock-Free EBR Reads\n(0 read-lock contention!)", xy=(3, 305), xytext=(3.1, 4200),
            arrowprops=dict(arrowstyle="->", color="#0B5345", lw=1.1), fontsize=7.6, fontweight="bold", color="#0B5345",
            bbox=dict(boxstyle="round,pad=0.24", fc="#E8F8F5", ec="#0B5345", lw=0.8))

fig.tight_layout()
save_fig(fig, "fig9_4family_pareto_and_sync")


# =====================================================================
# LaTeX Tables (booktabs) for Chapter 5 Evaluation
# =====================================================================
def fmt_tp(val):
    return f"{val/1000.0:.1f}K"

def fmt_rec(val):
    pct = val
    return "100.0\\%" if pct >= 99.995 else f"{pct:.2f}\\%"

tex_lines = []
tex_lines.append("% Auto-generated from stage6_4family_summary.json (162 verified runs)")
tex_lines.append("% Requires \\usepackage{booktabs, multirow}")
tex_lines.append("")
tex_lines.append("\\begin{table*}[t]")
tex_lines.append("\\centering")
tex_lines.append("\\caption{End-to-End Comparison of Four Architectural Families Across Six Benchmark Suites (Precision=100\\%, Duplicates=0 across all 162 runs).}")
tex_lines.append("\\label{tab:4family_master}")
tex_lines.append("\\resizebox{\\textwidth}{!}{%")
tex_lines.append("\\begin{tabular}{llrrrrrrrrrrrr}")
tex_lines.append("\\toprule")
tex_lines.append("\\textbf{Family} & \\textbf{Method} & \\multicolumn{2}{c}{\\textbf{S1: W=6K (P=16)}} & \\multicolumn{2}{c}{\\textbf{S2: 24K Act. (P=32)}} & \\multicolumn{2}{c}{\\textbf{S3: Churn (P=32)}} & \\multicolumn{2}{c}{\\textbf{S4: Skew+Drift (P=16)}} & \\multicolumn{2}{c}{\\textbf{S6: NVD-3K (P=32)}} & \\multicolumn{2}{c}{\\textbf{S6: NVD-9K (P=32)}} \\\\")
tex_lines.append("\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}\\cmidrule(lr){13-14}")
tex_lines.append(" & & Tput & Recall & Tput & Recall & Tput & Recall & Tput & Recall & Tput & Recall & Tput & Recall \\\\")
tex_lines.append("\\midrule")

fam_map = {
    "shared_bf": "Shared", "shared_ivf": "Shared", "shared_hnsw": "Shared",
    "cluster_exact": "Partitioned", "cluster_k2": "Partitioned", "s3j": "Adaptive-Part",
    "vs_bf_pdx": "VSJoin (Ours)", "vs_bf_ivfq": "VSJoin (Ours)", "vs_adaptive": "VSJoin (Ours)",
}
suites_cols = [
    "S1_w6000_", "S2_sift25k_w12k_P32_", "S3_churn_P32_",
    "S4_skew_P16_", "S6_real3k_P32_", "S6_real9k_P32_"
]
# Find max throughput per suite column for bolding
best_tp = {}
for pref in suites_cols:
    best_tp[pref] = max(by_tag[pref + m]["tput"] for m in METHOD_ORDER)

for idx, m in enumerate(METHOD_ORDER):
    if idx in (3, 6):
        tex_lines.append("\\midrule")
    cols = [fam_map[m], STYLE[m]["label"]]
    for pref in suites_cols:
        r = by_tag[pref + m]
        tp_s = fmt_tp(r["tput"])
        if r["tput"] >= best_tp[pref] * 0.999:
            tp_s = f"\\textbf{{{tp_s}}}"
        cols.append(tp_s)
        cols.append(fmt_rec(r["recall"]))
    tex_lines.append(" & ".join(cols) + " \\\\")

tex_lines.append("\\bottomrule")
tex_lines.append("\\end{tabular}%")
tex_lines.append("}")
tex_lines.append("\\end{table*}")
tex_lines.append("")

# Table 2: Multicore Scaling P=1..32
tex_lines.append("\\begin{table}[t]")
tex_lines.append("\\centering")
tex_lines.append("\\caption{Multicore Scaling on Kunpeng-920 (SIFT-12K, $W=6\\text{K}$, $\\theta=0.96$). Throughput in K rec/s and Speedup $P=32 / P=1$.}")
tex_lines.append("\\label{tab:4family_scaling}")
tex_lines.append("\\begin{tabular}{lrrrrrrr}")
tex_lines.append("\\toprule")
tex_lines.append("\\textbf{Method} & \\textbf{P=1} & \\textbf{P=4} & \\textbf{P=8} & \\textbf{P=16} & \\textbf{P=32} & \\textbf{Speedup} & \\textbf{R@P32} \\\\")
tex_lines.append("\\midrule")
for idx, m in enumerate(METHOD_ORDER):
    if idx in (3, 6):
        tex_lines.append("\\midrule")
    vals = [by_tag[f"S5_P{p}_{m}"]["tput"] for p in [1, 4, 8, 16, 32]]
    sp = vals[-1] / vals[0]
    r32 = fmt_rec(by_tag[f"S5_P32_{m}"]["recall"])
    row = [STYLE[m]["label"]] + [f"{v/1000.0:.1f}" for v in vals] + [f"{sp:.1f}$\\times$", r32]
    if m == "vs_bf_ivfq":
        row[5] = f"\\textbf{{{row[5]}}}"
    tex_lines.append(" & ".join(row) + " \\\\")
tex_lines.append("\\bottomrule")
tex_lines.append("\\end{tabular}")
tex_lines.append("\\end{table}")

tex_path = os.path.join(OUT_DIR, "stage6_4family_latex_tables.tex")
with open(tex_path, "w", encoding="utf-8") as f:
    f.write("\n".join(tex_lines) + "\n")
print(f"Saved {tex_path}")
