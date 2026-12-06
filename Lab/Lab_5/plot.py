import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sizes = []
t1_list, t2_list, t4_list, t8_list = [], [], [], []
s2_list, s4_list, s8_list = [], [], []

with open("results.csv", "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        sizes.append(int(row["size"]))
        t1_list.append(float(row["t1"]))
        t2_list.append(float(row["t2"]))
        t4_list.append(float(row["t4"]))
        t8_list.append(float(row["t8"]))
        s2_list.append(float(row["s2"]))
        s4_list.append(float(row["s4"]))
        s8_list.append(float(row["s8"]))

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.plot(sizes, t1_list, marker='o', label='1 поток')
plt.plot(sizes, t2_list, marker='s', label='2 потока')
plt.plot(sizes, t4_list, marker='^', label='4 потока')
plt.plot(sizes, t8_list, marker='d', label='8 потоков')
plt.title('Время выполнения (сек)')
plt.xlabel('Количество элементов')
plt.ylabel('Время (с)')
plt.grid(True)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(sizes, s2_list, marker='s', label='2 потока')
plt.plot(sizes, s4_list, marker='^', label='4 потока')
plt.plot(sizes, s8_list, marker='d', label='8 потоков')
plt.title('Ускорение S_p = T_1 / T_p')
plt.xlabel('Количество элементов')
plt.ylabel('Ускорение')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig("plot_speedup.png", dpi=150)
print("График успешно сохранен в plot_speedup.png")
