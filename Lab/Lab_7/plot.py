import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = os.path.dirname(os.path.abspath(__file__))

omp_rows = []
with open(os.path.join(d, "results_omp.csv"), "r") as f:
    for r in csv.DictReader(f):
        omp_rows.append({
            "p": int(r["threads"]),
            "row": float(r["row_s"]),
            "col": float(r["col_s"]),
            "blk": float(r["blk_s"]),
            "rss_mb": float(r["rss_kb"]) / 1024.0,
        })

mpi_rows = []
with open(os.path.join(d, "results_mpi.csv"), "r") as f:
    for r in csv.DictReader(f):
        mpi_rows.append({
            "p": int(r["procs"]),
            "row": float(r["row_s"]),
            "col": float(r["col_s"]),
            "blk": float(r["blk_s"]),
            "total_rss_mb": float(r["total_rss_kb"]) / 1024.0,
            "proc_rss_mb": float(r["max_proc_rss_kb"]) / 1024.0,
        })

ps = [r["p"] for r in omp_rows]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
titles = ["По строкам", "По столбцам", "Блочное разбиение"]
keys = ["row", "col", "blk"]

for ax, title, key in zip(axes, titles, keys):
    omp_t = [r[key] for r in omp_rows]
    mpi_t = [r[key] for r in mpi_rows]
    ax.plot(ps, omp_t, marker="o", lw=2, label="OpenMP")
    ax.plot(ps, mpi_t, marker="s", lw=2, label="MPI")
    ax.set_title(title)
    ax.set_xlabel("Потоки / Процессы (p)")
    ax.set_ylabel("Время (с)")
    ax.set_xticks(ps)
    ax.grid(True, alpha=0.35)
    ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(d, "plot_time.png"), dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

mpi_tot = [r["total_rss_mb"] for r in mpi_rows]
omp_tot = [r["rss_mb"] for r in omp_rows]
mpi_proc = [r["proc_rss_mb"] for r in mpi_rows]
pct = [o / m * 100.0 for o, m in zip(omp_tot, mpi_tot)]

x = range(len(ps))
w = 0.35
axes[0].bar([i - w/2 for i in x], mpi_tot, width=w, label="MPI (суммарно)")
axes[0].bar([i + w/2 for i in x], omp_tot, width=w, label="OpenMP (процесс)")
axes[0].plot(list(x), mpi_proc, marker="^", color="crimson", lw=2, label="MPI (на 1 процесс)")
axes[0].set_title("Потребление памяти (MaxRSS, МБ)")
axes[0].set_xlabel("Потоки / Процессы (p)")
axes[0].set_ylabel("Память (МБ)")
axes[0].set_xticks(list(x))
axes[0].set_xticklabels([str(p) for p in ps])
axes[0].grid(True, axis="y", alpha=0.35)
axes[0].legend()

axes[1].bar(list(x), pct, width=0.45, color="tab:green", label="OpenMP (% от MPI)")
axes[1].axhline(100.0, color="crimson", linestyle="--", lw=1.5, label="База MPI (100%)")
for i, val in enumerate(pct):
    axes[1].text(i, val + 0.5, f"{val:.2f}%", ha="center", va="bottom", fontsize=9)
axes[1].set_title("Память OpenMP в % от MPI (база = 100%)")
axes[1].set_xlabel("Потоки / Процессы (p)")
axes[1].set_ylabel("Доля от MPI (%)")
axes[1].set_xticks(list(x))
axes[1].set_xticklabels([str(p) for p in ps])
axes[1].set_ylim(80, 108)
axes[1].grid(True, axis="y", alpha=0.35)
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(d, "plot_memory.png"), dpi=150)
plt.close()
print("Plots saved.")
