import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_PATH = r"C:\Users\Pc\.gemini\antigravity\brain\c562bbab-5672-4461-bb2a-d5b392616806\scratch\stage6_data\stage6_4family_summary.json"
OUT_DIR = r"C:\Users\Pc\.gemini\antigravity\brain\c562bbab-5672-4461-bb2a-d5b392616806\figures"

with open(DATA_PATH, "r", encoding="utf-8-sig") as f:
    rows = json.load(f)
by_tag = {r["tag"]: r for r in rows}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

STYLE = {
    "cluster_exact": {"label": "LF-ClusterJoin (Exact, k=0)", "color": "#8E44AD", "ls": "-.", "marker": "D", "lw": 2.1},
    "cluster_k2":    {"label": "LF-ClusterJoin (Top-2, k=2)", "color": "#E67E22", "ls": "-",  "marker": "P", "lw": 2.2},
    "s3j":           {"label": "S3J (DEBS'23 Official 2-Layer)", "color": "#C0392B", "ls": ":", "marker": "X", "lw": 2.2},
    "shared_bf":     {"label": "Shared-BF (Ref)",              "color": "#7F8C8D", "ls": "--", "marker": "s", "lw": 1.6},
    "vs_adaptive":   {"label": "VSJoin-Adaptive (Ours)",       "color": "#0B5345", "ls": "-",  "marker": "h", "lw": 2.5},
}
FOCUS = ["cluster_exact", "cluster_k2", "s3j", "shared_bf", "vs_adaptive"]

fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.4))

# Panel (a): Window Size Sensitivity (SIFT-12K, P=16, W=1K..12K)
ax = axes[0, 0]
ws = [1000, 3000, 6000, 12000]
xp = np.arange(len(ws))
for m in FOCUS:
    st = STYLE[m]
    ys = [by_tag[f"S1_w{w}_{m}"]["tput"] / 1000.0 for w in ws]
    ax.plot(xp, ys, label=st["label"], color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=6.2)
ax.set_xticks(xp)
ax.set_xticklabels(["W=1K", "W=3K", "W=6K", "W=12K"])
ax.set_ylabel("Throughput (K rec/s)")
ax.set_title("(a) Window Size Sensitivity (SIFT-12K, P=16, th=0.96)")
ax.set_ylim(0, 365)
for idx, w in enumerate(ws):
    rc = by_tag[f"S1_w{w}_cluster_k2"]["recall"]
    tp = by_tag[f"S1_w{w}_cluster_k2"]["tput"] / 1000.0
    ax.text(idx, tp + 8, f"R={rc:.1f}%", ha="center", fontsize=7.6, color="#BA4A00", fontweight="bold")

# Panel (b): Multicore Scaling & Recall Decay vs P (SIFT-12K, W=6K)
ax = axes[0, 1]
ps = [1, 4, 8, 16, 32]
for m in FOCUS:
    st = STYLE[m]
    ys = [by_tag[f"S5_P{p}_{m}"]["tput"] / 1000.0 for p in ps]
    ax.plot(ps, ys, label=st["label"], color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=6.2)
ax.set_xticks(ps)
ax.set_xlabel("Parallelism P (worker threads)")
ax.set_ylabel("Throughput (K rec/s)")
ax.set_title("(b) Multicore Scaling & Recall Decay vs P (SIFT-12K, W=6K)")
ax.set_ylim(0, 215)
ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.grid(False)
cj_r = [by_tag[f"S5_P{p}_cluster_k2"]["recall"] for p in ps]
ax2.plot(ps, cj_r, color="#D35400", ls=":", marker="o", lw=1.6, ms=5, alpha=0.85)
ax2.set_ylabel("ClusterJoin-Top2 Recall (%)", color="#BA4A00")
ax2.tick_params(axis="y", colors="#BA4A00")
ax2.set_ylim(88.5, 101.0)
for p, r in zip(ps, cj_r):
    ax2.text(p, r - 0.85, f"{r:.1f}%", ha="center", fontsize=7.5, color="#BA4A00", fontweight="bold")

# Panel (c): Cross-Workload Comparison (6 Key Scenarios)
ax = axes[1, 0]
scenarios = [
    ("S1: W=6K\n(P=16)", "S1_w6000_"),
    ("S2: 24K Act.\n(P=32)", "S2_sift25k_w12k_P32_"),
    ("S3: Churn\n(P=32)", "S3_churn_P32_"),
    ("S4: Skew+Drift\n(P=16)", "S4_skew_P16_"),
    ("S6: NVD-3K\n384D (P=32)", "S6_real3k_P32_"),
    ("S6: NVD-9K\n384D (P=32)", "S6_real9k_P32_"),
]
x = np.arange(len(scenarios))
w = 0.20
bar_methods = ["cluster_exact", "cluster_k2", "s3j", "vs_adaptive"]
for idx, m in enumerate(bar_methods):
    vals = [by_tag[pref + m]["tput"] / 1000.0 for _, pref in scenarios]
    ax.bar(x + (idx - 1.5) * w, vals, width=w, label=STYLE[m]["label"],
           color=STYLE[m]["color"], edgecolor="#222", lw=0.45)
ax.set_xticks(x)
ax.set_xticklabels([s[0] for s in scenarios], fontsize=8.0)
ax.set_ylabel("Throughput (K rec/s)")
ax.set_title("(c) Faithful Partitioned Baselines vs VSJoin Across 6 Workloads")
ax.set_ylim(0, 250)
ax.annotate("Skew collapse:\n26.4K (-2.5x)", xy=(3 - 0.5*w, 26.4), xytext=(2.25, 92),
            arrowprops=dict(arrowstyle="->", color="#B03A2E", lw=1.0),
            fontsize=7.5, fontweight="bold", color="#B03A2E",
            bbox=dict(boxstyle="round,pad=0.2", fc="#FDEDEC", ec="#B03A2E", lw=0.7))
ax.annotate("R=84.5%", xy=(4 - 0.5*w, 72.6), xytext=(4 - 0.5*w, 86),
            ha="center", fontsize=7.4, fontweight="bold", color="#B03A2E")
ax.annotate("R=85.7%", xy=(5 - 0.5*w, 40.3), xytext=(5 - 0.5*w, 54),
            ha="center", fontsize=7.4, fontweight="bold", color="#B03A2E")

# Panel (d): v1 (Mutex-Locked) vs v2 (Lock-Free Official 2-Layer) Before/After Audit!
ax = axes[1, 1]
cases = [
    ("CJ-Exact\nS5 P=32", 36.3, by_tag["S5_P32_cluster_exact"]["tput"]/1000.0),
    ("CJ-Exact\nS2 24K P=32", 16.3, by_tag["S2_sift25k_w12k_P32_cluster_exact"]["tput"]/1000.0),
    ("CJ-Exact\nS3 Churn P=32", 57.5, by_tag["S3_churn_P32_cluster_exact"]["tput"]/1000.0),
    ("S3J\nS5 P=8", 7.4, by_tag["S5_P8_s3j"]["tput"]/1000.0),
    ("S3J\nS1 W=6K P=16", 17.7, by_tag["S1_w6000_s3j"]["tput"]/1000.0),
    ("S3J\nS2 24K P=32", 12.2, by_tag["S2_sift25k_w12k_P32_s3j"]["tput"]/1000.0),
]
xc = np.arange(len(cases))
v1s = [c[1] for c in cases]
v2s = [c[2] for c in cases]
ax.bar(xc - 0.19, v1s, width=0.36, color="#BDC3C7", edgecolor="#333", lw=0.5, label="v1 (Mutex Reads / Incomplete S3J)")
ax.bar(xc + 0.19, v2s, width=0.36, color="#2E86C1", edgecolor="#222", lw=0.5, label="v2 (Lock-Free EBR + Official 2-Layer S3J)")
ax.set_xticks(xc)
ax.set_xticklabels([c[0] for c in cases], fontsize=7.8)
ax.set_ylabel("Throughput (K rec/s)")
ax.set_title("(d) Baseline Fairness Upgrade: v1 vs v2 (All 100% Exact)")
ax.set_ylim(0, 96)
ax.legend(loc="upper right", fontsize=7.8, frameon=True)
for i, (old_v, new_v) in enumerate(zip(v1s, v2s)):
    gain = (new_v / old_v - 1.0) * 100.0
    ax.text(i + 0.19, new_v + 1.8, f"+{gain:.0f}%", ha="center", fontsize=7.6, fontweight="bold", color="#1B4F72")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03), frameon=True, framealpha=0.95)
fig.tight_layout()
out_png = os.path.join(OUT_DIR, "fig10_s3j_and_clustered_join_analysis.png")
out_pdf = os.path.join(OUT_DIR, "fig10_s3j_and_clustered_join_analysis.pdf")
fig.savefig(out_png, dpi=300, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_png)
