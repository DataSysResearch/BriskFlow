import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S7_PATH = r"C:\Users\Pc\.gemini\antigravity\brain\c562bbab-5672-4461-bb2a-d5b392616806\scratch\stage7_data\stage7_vldb_summary.json"
X86_PATH = r"C:\Users\Pc\.gemini\antigravity\brain\c562bbab-5672-4461-bb2a-d5b392616806\scratch\x86_port\x86_4family_summary.json"
OUT_DIR = r"C:\Users\Pc\.gemini\antigravity\brain\c562bbab-5672-4461-bb2a-d5b392616806\figures"
os.makedirs(OUT_DIR, exist_ok=True)

with open(S7_PATH, "r", encoding="utf-8-sig") as f:
    s7_rows = json.load(f)
s7 = {r["tag"]: r for r in s7_rows}

with open(X86_PATH, "r", encoding="utf-8-sig") as f:
    x86_rows = json.load(f)
x86 = {r["tag"]: r for r in x86_rows}

STYLE = {
    "shared_bf":     {"label": "Shared-BF",           "color": "#7F8C8D", "ls": "--", "marker": "s", "lw": 1.6},
    "shared_ivf":    {"label": "Shared-IVF",          "color": "#3498DB", "ls": "--", "marker": "^", "lw": 1.8},
    "shared_hnsw":   {"label": "Shared-HNSW",         "color": "#2980B9", "ls": ":",  "marker": "v", "lw": 1.8},
    "cluster_exact": {"label": "LF-ClusterJoin (Ex)", "color": "#8E44AD", "ls": "-.", "marker": "D", "lw": 1.9},
    "cluster_k2":    {"label": "LF-ClusterJoin (k=2)","color": "#E67E22", "ls": "-.", "marker": "P", "lw": 2.0},
    "s3j":           {"label": "S3J (DEBS'23 2-Lyr)", "color": "#C0392B", "ls": ":",  "marker": "X", "lw": 1.9},
    "vs_bf_pdx":     {"label": "VSJoin-PDX (L1)",     "color": "#27AE60", "ls": "-",  "marker": "o", "lw": 2.1},
    "vs_bf_ivfq":    {"label": "VSJoin-IVF-PDX (L2)", "color": "#16A085", "ls": "-",  "marker": "*", "lw": 2.4},
    "vs_adaptive":   {"label": "VSJoin-Adaptive",     "color": "#0B5345", "ls": "-",  "marker": "h", "lw": 2.5},
}
METHODS = ["shared_bf", "shared_ivf", "shared_hnsw", "cluster_exact", "cluster_k2", "s3j", "vs_bf_pdx", "vs_bf_ivfq", "vs_adaptive"]
SHORT = ["S-BF", "S-IVF", "S-HNSW", "CJ-Ex", "CJ-k2", "S3J", "VS-PDX", "VS-IVFQ", "VS-Adp"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

def save_fig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.png & .pdf")

# =====================================================================
# FIG 11: 100K Stream / 50K-100K Active Windows + 768D/1536D LLM + Dim-Aware Adaptive
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9))

# Panel (a): 100K Stream (200K inputs) 50K & 100K Active Windows (P=32)
ax = axes[0]
x = np.arange(len(METHODS))
w = 0.38
y50 = [s7[f"S7C_100k_50Kact_P32_{m}"]["tput"] / 1000.0 for m in METHODS]
y100 = [s7[f"S7C_100k_100Kact_P32_{m}"]["tput"] / 1000.0 for m in METHODS]
ax.bar(x - w/2, y50, width=w, color="#2E86C1", edgecolor="#222", lw=0.5, label="50K Active Window (W=25K/side)")
ax.bar(x + w/2, y100, width=w, color="#148F77", edgecolor="#222", lw=0.5, label="100K Active Window (W=50K/side)")
ax.set_xticks(x)
ax.set_xticklabels(SHORT, rotation=30, ha="right")
ax.set_ylabel("Throughput (K rec/s)")
ax.set_title("(a) 100K Stream: 50K & 100K Active Windows (P=32)")
ax.set_ylim(0, 96)
ax.legend(loc="upper left", fontsize=8.0, frameon=True)
ax.annotate("78.6K (22.4x S-BF)\n53.3K (33.2x S-BF)\nR=100% / 99.99%",
            xy=(7 - w/2, y50[7]), xytext=(2.8, 74.5),
            arrowprops=dict(arrowstyle="->", color="#0B5345", lw=1.2),
            fontsize=7.6, fontweight="bold", color="#0B5345",
            bbox=dict(boxstyle="round,pad=0.22", fc="#E8F8F5", ec="#0B5345", lw=0.8))
ax.annotate("R=93.5%/94.1%", xy=(4 - w/2, y50[4]), xytext=(4.0, 41.0),
            ha="center", fontsize=7.2, fontweight="bold", color="#B03A2E")

# Panel (b): 768D & 1536D LLM Embeddings (8K Active, P=32)
ax = axes[1]
y768 = [s7[f"S7B_llm768d_P32_{m}"]["tput"] / 1000.0 for m in METHODS]
y1536 = [s7[f"S7B_llm1536d_P32_{m}"]["tput"] / 1000.0 for m in METHODS]
ax.bar(x - w/2, y768, width=w, color="#5DADE2", edgecolor="#222", lw=0.5, label="768D LLM (BGE-base / MPNet)")
ax.bar(x + w/2, y1536, width=w, color="#1ABC9C", edgecolor="#222", lw=0.5, label="1536D LLM (OpenAI-3-small)")
ax.set_xticks(x)
ax.set_xticklabels(SHORT, rotation=30, ha="right")
ax.set_ylabel("Throughput (K rec/s)")
ax.set_title("(b) Mainstream LLM Embeddings 768D & 1536D (P=32)")
ax.set_ylim(0, 114)
ax.legend(loc="upper left", fontsize=8.0, frameon=True)
ax.annotate("94.6K (7.0x S3J)\nR=100%",
            xy=(8 - w/2, y768[8]), xytext=(4.9, 98.5),
            arrowprops=dict(arrowstyle="->", color="#0B5345", lw=1.1),
            fontsize=7.6, fontweight="bold", color="#0B5345",
            bbox=dict(boxstyle="round,pad=0.2", fc="#E8F8F5", ec="#0B5345", lw=0.8))
ax.annotate("57.8K\n(7.8x S3J)",
            xy=(7 + w/2, y1536[7]), xytext=(6.65, 75.5),
            arrowprops=dict(arrowstyle="->", color="#0E6251", lw=1.0),
            fontsize=7.3, fontweight="bold", color="#0E6251")

# Panel (c): Dimension-Aware Adaptive Fix across d = 128, 384, 768, 1536
ax = axes[2]
dims_lbl = ["128D\n(SIFT 24K)", "384D\n(NVD P=16)", "384D\n(NVD P=32)", "768D\n(LLM P=32)", "1536D\n(LLM P=32)"]
tags_dim = [
    ("S7D_microarch_P32_vs_bf_pdx",  "S7D_microarch_P32_vs_bf_ivfq",  "S7D_microarch_P32_vs_adaptive"),
    ("S7A_real9k_P16_vs_bf_pdx",     "S7A_real9k_P16_vs_bf_ivfq",     "S7A_real9k_P16_vs_adaptive"),
    ("S7A_real9k_P32_vs_bf_pdx",     "S7A_real9k_P32_vs_bf_ivfq",     "S7A_real9k_P32_vs_adaptive"),
    ("S7B_llm768d_P32_vs_bf_pdx",    "S7B_llm768d_P32_vs_bf_ivfq",    "S7B_llm768d_P32_vs_adaptive"),
    ("S7B_llm1536d_P32_vs_bf_pdx",   "S7B_llm1536d_P32_vs_bf_ivfq",   "S7B_llm1536d_P32_vs_adaptive"),
]
xd = np.arange(len(dims_lbl))
wd = 0.25
v_pdx = [s7[t[0]]["tput"] / 1000.0 for t in tags_dim]
v_ivf = [s7[t[1]]["tput"] / 1000.0 for t in tags_dim]
v_adp = [s7[t[2]]["tput"] / 1000.0 for t in tags_dim]
ax.bar(xd - wd, v_pdx, width=wd, color="#27AE60", edgecolor="#222", lw=0.5, label="VSJoin-PDX (L1)")
ax.bar(xd,      v_ivf, width=wd, color="#16A085", edgecolor="#222", lw=0.5, label="VSJoin-IVF-PDX (L2)")
ax.bar(xd + wd, v_adp, width=wd, color="#0B5345", edgecolor="#222", lw=0.5, label="VSJoin-Adaptive (Dim-Aware)")
ax.set_xticks(xd)
ax.set_xticklabels(dims_lbl, fontsize=8.0)
ax.set_ylabel("Throughput (K rec/s)")
ax.set_title("(c) Dim-Aware Adaptive Selector (d=128..1536)")
ax.set_ylim(0, 178)
ax.legend(loc="upper right", fontsize=7.8, frameon=True)
for i in range(len(dims_lbl)):
    best_manual = max(v_pdx[i], v_ivf[i])
    ratio = v_adp[i] / best_manual * 100.0
    ax.text(i + wd, v_adp[i] + 3.0, f"{ratio:.0f}%", ha="center", fontsize=7.4, fontweight="bold", color="#0B5345")

fig.tight_layout()
save_fig(fig, "fig11_scale_100k_and_llm_highdim")


# =====================================================================
# FIG 12: Microarchitectural Factor Ablation, Kernel Futex Overhead, & x86_64 AVX2 Verification
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9))

# Panel (a): Factor-by-Factor Microarchitectural Ablation (SIFT-25K 24K Active, P=32)
ax = axes[0]
abl_keys = [
    ("Shared-BF\n(RWL + Float32)",          "S7D_microarch_P32_shared_bf",     "#7F8C8D"),
    ("+EBR + Sharding\n(VS-Sealed, no PDX)", "S7D_microarch_P32_vs_bf_sealed",  "#5DADE2"),
    ("+PDX 8-bit NEON\n(VS-PDX L1)",         "S7D_microarch_P32_vs_bf_pdx",     "#27AE60"),
    ("+Async L2 IVF\n(VS-IVF-PDX L2)",       "S7D_microarch_P32_vs_bf_ivfq",    "#16A085"),
    ("+Dim-Aware Cost\n(VS-Adaptive)",       "S7D_microarch_P32_vs_adaptive",   "#0B5345"),
]
ya = np.arange(len(abl_keys))
tp_a = [s7[k]["tput"] / 1000.0 for _, k, _ in abl_keys]
sys_a = [s7[k]["sys_s"] for _, k, _ in abl_keys]
cols_a = [c for _, _, c in abl_keys]
ax.barh(ya, tp_a, color=cols_a, edgecolor="#222", lw=0.6, height=0.62)
ax.set_yticks(ya)
ax.set_yticklabels([lbl for lbl, _, _ in abl_keys], fontsize=8.3)
ax.invert_yaxis()
ax.set_xlabel("Throughput (K rec/s)")
ax.set_title("(a) Factor-by-Factor Ablation (24K Active, P=32)")
ax.set_xlim(0, 215)
base_tp = tp_a[0]
for i, (tp, sy) in enumerate(zip(tp_a, sys_a)):
    sp = tp / base_tp
    ax.text(tp + 3.0, i, f"{tp:.1f}K ({sp:.1f}x, sys={sy:.2f}s)", va="center",
            fontsize=7.7, fontweight="bold" if i >= 2 else "normal",
            color="#0B5345" if i >= 3 else "#1B2631")

# Panel (b): Kernel Futex Context Switches (nvcsw) & Sys CPU Time at 100K Active Window (P=32)
ax = axes[1]
xm = np.arange(len(METHODS))
nvcsw_100k = [s7[f"S7C_100k_100Kact_P32_{m}"]["nvcsw"] / 1000.0 for m in METHODS]
sys_100k = [s7[f"S7C_100k_100Kact_P32_{m}"]["sys_s"] for m in METHODS]
b1 = ax.bar(xm - 0.19, nvcsw_100k, width=0.36, color="#E74C3C", edgecolor="#222", lw=0.5, label="Voluntary Ctx Switches (K futex sleeps)")
ax.set_yscale("log")
ax.set_xticks(xm)
ax.set_xticklabels(SHORT, rotation=30, ha="right")
ax.set_ylabel("Voluntary Ctx Switches (K, log)", color="#922B21")
ax.tick_params(axis="y", colors="#922B21")
ax.set_ylim(2, 900)
ax.set_title("(b) Kernel Contention at 100K Active (P=32)")

ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.grid(False)
b2 = ax2.bar(xm + 0.19, sys_100k, width=0.36, color="#34495E", edgecolor="#222", lw=0.5, alpha=0.88, label="Kernel sys CPU Time (s)")
ax2.set_ylabel("Kernel sys CPU Time (s)", color="#2C3E50")
ax2.set_ylim(0, 128)
# Combine legend
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5, frameon=True)
ax2.annotate("21x lower sys\n(5.1s vs 107.6s)",
             xy=(8 + 0.19, sys_100k[8]), xytext=(5.5, 42.0),
             arrowprops=dict(arrowstyle="->", color="#0B5345", lw=1.1),
             fontsize=7.5, fontweight="bold", color="#0B5345",
             bbox=dict(boxstyle="round,pad=0.2", fc="#E8F8F5", ec="#0B5345", lw=0.7))

# Panel (c): Cross-Architecture Verification on Intel Core i7-12700KF (x86_64 AVX2/FMA)
ax = axes[2]
ps_x = [1, 4, 8, 16]
for m in METHODS:
    st = STYLE[m]
    ys = [x86[f"x86_P{p}_{m}"]["tput"] / 1000.0 for p in ps_x]
    ax.plot(ps_x, ys, label=st["label"], color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=5.8)
ax.set_xticks(ps_x)
ax.set_xlabel("Parallelism P (Intel i7-12700KF threads)")
ax.set_ylabel("Throughput (K rec/s)")
ax.set_title("(c) x86_64 AVX2 Cross-Arch Check (SIFT-12K, W=6K)")
ax.set_ylim(0, 255)
ax.annotate("220.2K/s (R=100%)\n4.4x S-BF / 5.5x S3J\n3.5x LF-CJ / 2.0x S-IVF",
            xy=(16, x86["x86_P16_vs_adaptive"]["tput"]/1000.0),
            xytext=(5.2, 200),
            arrowprops=dict(arrowstyle="->", color="#0B5345", lw=1.2),
            fontsize=7.5, fontweight="bold", color="#0B5345",
            bbox=dict(boxstyle="round,pad=0.22", fc="#E8F8F5", ec="#0B5345", lw=0.8))

handles, leg_labels = axes[2].get_legend_handles_labels()
fig.legend(handles, leg_labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.09), frameon=True, framealpha=0.95)
fig.tight_layout()
save_fig(fig, "fig12_microarch_ablation_and_x86")


# =====================================================================
# LaTeX Tables for Stage 7 (100K/50K-100K, 768D/1536D, Ablation, x86_64)
# =====================================================================
def fmt_k(v): return f"{v/1000.0:.1f}K"
def fmt_r(v): return "100.0\\%" if v >= 99.995 else f"{v:.2f}\\%"

tex = []
tex.append("% Auto-generated Stage 7 VLDB/SIGMOD Gap-Closer Tables")
tex.append("\\begin{table*}[t]")
tex.append("\\centering")
tex.append("\\caption{Scalability to 100K Streams (50K--100K Active Windows), High-Dimensional LLM Embeddings (768D/1536D), and Cross-Architecture x86\\_64 Verification (Precision=100\\%, Duplicates=0 across all runs).}")
tex.append("\\label{tab:vldb_scale_highdim_x86}")
tex.append("\\resizebox{\\textwidth}{!}{%")
tex.append("\\begin{tabular}{llrrrrrrrrrr}")
tex.append("\\toprule")
tex.append("\\textbf{Family} & \\textbf{Method} & \\multicolumn{2}{c}{\\textbf{100K: 50K Act. (ARM64)}} & \\multicolumn{2}{c}{\\textbf{100K: 100K Act. (ARM64)}} & \\multicolumn{2}{c}{\\textbf{768D LLM (ARM64)}} & \\multicolumn{2}{c}{\\textbf{1536D LLM (ARM64)}} & \\multicolumn{2}{c}{\\textbf{x86\\_64 i7-12700KF (P=16)}} \\\\")
tex.append("\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}")
tex.append(" & & Tput & Recall & Tput & Recall & Tput & Recall & Tput & Recall & Tput & Recall \\\\")
tex.append("\\midrule")
fam_map = {
    "shared_bf": "Shared", "shared_ivf": "Shared", "shared_hnsw": "Shared",
    "cluster_exact": "LF-Part", "cluster_k2": "LF-Part", "s3j": "S3J (2-Lyr)",
    "vs_bf_pdx": "VSJoin", "vs_bf_ivfq": "VSJoin", "vs_adaptive": "VSJoin",
}
best_50 = max(s7[f"S7C_100k_50Kact_P32_{m}"]["tput"] for m in METHODS)
best_100 = max(s7[f"S7C_100k_100Kact_P32_{m}"]["tput"] for m in METHODS)
best_768 = max(s7[f"S7B_llm768d_P32_{m}"]["tput"] for m in METHODS)
best_1536 = max(s7[f"S7B_llm1536d_P32_{m}"]["tput"] for m in METHODS)
best_x86 = max(x86[f"x86_P16_{m}"]["tput"] for m in METHODS)

for idx, m in enumerate(METHODS):
    if idx in (3, 6): tex.append("\\midrule")
    r50 = s7[f"S7C_100k_50Kact_P32_{m}"]
    r100 = s7[f"S7C_100k_100Kact_P32_{m}"]
    r768 = s7[f"S7B_llm768d_P32_{m}"]
    r1536 = s7[f"S7B_llm1536d_P32_{m}"]
    rx = x86[f"x86_P16_{m}"]
    def bold_if(v, b): return f"\\textbf{{{fmt_k(v)}}}" if v >= b * 0.999 else fmt_k(v)
    row = [
        fam_map[m], STYLE[m]["label"],
        bold_if(r50["tput"], best_50), fmt_r(r50["recall"]),
        bold_if(r100["tput"], best_100), fmt_r(r100["recall"]),
        bold_if(r768["tput"], best_768), fmt_r(r768["recall"]),
        bold_if(r1536["tput"], best_1536), fmt_r(r1536["recall"]),
        bold_if(rx["tput"], best_x86), fmt_r(rx["recall"]),
    ]
    tex.append(" & ".join(row) + " \\\\")
tex.append("\\bottomrule")
tex.append("\\end{tabular}%")
tex.append("}")
tex.append("\\end{table*}")

tex_path = os.path.join(OUT_DIR, "stage7_vldb_latex_tables.tex")
with open(tex_path, "w", encoding="utf-8") as f:
    f.write("\n".join(tex) + "\n")
print(f"Saved {tex_path}")
