import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot_benchmark(csv_file, title, out_png, xlabel="Количество вершин (N)"):
    sizes = []
    t1, t2, t4, t8 = [], [], [], []
    s2, s4, s8 = [], [], []

    with open(csv_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sizes.append(int(row["vertices"]))
            t1.append(float(row["p1"]))
            t2.append(float(row["p2"]))
            t4.append(float(row["p4"]))
            t8.append(float(row["p8"]))
            s2.append(float(row["s2"]))
            s4.append(float(row["s4"]))
            s8.append(float(row["s8"]))

    plt.figure(figsize=(11, 4.8))

    plt.subplot(1, 2, 1)
    plt.plot(sizes, t1, marker='o', lw=2, label='1 процесс')
    plt.plot(sizes, t2, marker='s', lw=2, label='2 процесса')
    plt.plot(sizes, t4, marker='^', lw=2, label='4 процесса')
    plt.plot(sizes, t8, marker='d', lw=2, label='8 процессов')
    plt.title(f'{title}: Время выполнения')
    plt.xlabel(xlabel)
    plt.ylabel('Время (с)')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(sizes, s2, marker='s', lw=2, label='2 процесса')
    plt.plot(sizes, s4, marker='^', lw=2, label='4 процесса')
    plt.plot(sizes, s8, marker='d', lw=2, label='8 процессов')
    plt.axhline(2, color='gray', linestyle=':', alpha=0.5, label='Идеал p=2')
    plt.axhline(4, color='gray', linestyle='--', alpha=0.5, label='Идеал p=4')
    plt.axhline(8, color='gray', linestyle='-.', alpha=0.5, label='Идеал p=8')
    plt.title(f'{title}: Ускорение S(p) = T(1) / T(p)')
    plt.xlabel(xlabel)
    plt.ylabel('Ускорение')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"График сохранен в {out_png}")

if __name__ == "__main__":
    import os
    d = os.path.dirname(os.path.abspath(__file__))
    plot_benchmark(os.path.join(d, "results_prim.csv"), "Алгоритм Прима (MPI)", os.path.join(d, "plot_prim.png"))
    plot_benchmark(os.path.join(d, "results_kl.csv"), "Алгоритм Кернигана-Лина (MPI)", os.path.join(d, "plot_kl.png"))
