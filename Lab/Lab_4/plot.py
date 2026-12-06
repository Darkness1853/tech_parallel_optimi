import csv, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = []
with open("results.csv") as f:
    for r in csv.DictReader(f):
        for k in ("time_total","time_init","time_matvec","time_dot","time_axpy","time_scale"):
            r[k] = float(r[k])
        r["threads"] = int(r["threads"])
        r["run"]     = int(r["run"])
        rows.append(r)

def geo(vals):
    return math.exp(sum(math.log(v) for v in vals) / len(vals))

threads = [1, 2, 4, 8]

seq_runs = [next(r["time_total"] for r in rows if r["mode"]=="seq" and r["run"]==i)
            for i in range(1,6)]
seq_gm = geo(seq_runs)

print(f"{'Режим':<16}{'Потоки':>8}" + "".join(f"{'Пуск '+str(i):>10}" for i in range(1,6)) + f"{'GM':>12}")
print("-"*80)
print(f"{'Последовательный':<16}{1:>8}" + "".join(f"{v:>10.4f}" for v in seq_runs) + f"{seq_gm:>12.4f}")

omp_gm = []
for t in threads:
    runs = [next(r["time_total"] for r in rows if r["mode"]=="omp" and r["threads"]==t and r["run"]==i)
            for i in range(1,6)]
    g = geo(runs); omp_gm.append(g)
    print(f"{'OpenMP':<16}{t:>8}" + "".join(f"{v:>10.4f}" for v in runs) + f"{g:>12.4f}")

print("\nУскорение (GM):")
for t, g in zip(threads, omp_gm):
    print(f"  {t} потоков: S = {seq_gm/g:.3f}")

fig, ax = plt.subplots(figsize=(9,5.5))
ax.axhline(seq_gm, color="crimson", ls="--", lw=2,
           label=f"Sequential ({seq_gm:.4f} s)")
ax.plot(threads, omp_gm, marker="o", ms=9, lw=2, color="tab:blue",
        label="OpenMP")
for t, g in zip(threads, omp_gm):
    ax.annotate(f"{g:.4f}", (t, g), textcoords="offset points",
                xytext=(0,10), ha="center", fontsize=9, color="tab:blue")
ax.set_xlabel("Threads"); ax.set_ylabel("GM time, s")
ax.set_title("CG: time vs #threads"); ax.set_xticks(threads)
ax.grid(alpha=.35); ax.legend()
plt.tight_layout(); plt.savefig("plot_time.png", dpi=150)
