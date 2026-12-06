#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <mpi.h>

#define INF 1000000000

static inline int get_edge_weight(int u, int v, unsigned int seed) {
    if (u == v) return 0;
    int min_idx = (u < v) ? u : v;
    int max_idx = (u < v) ? v : u;
    unsigned int h = (unsigned int)min_idx * 1000003u + (unsigned int)max_idx;
    h ^= seed;
    h = h * 1103515245u + 12345u;
    return (int)((h % 100) + 1);
}

long long compute_cut_size(int n, const int *part, unsigned int seed) {
    long long cut = 0;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (part[i] != part[j]) {
                cut += get_edge_weight(i, j, seed);
            }
        }
    }
    return cut;
}

long long kernighan_lin_parallel(int n, int max_passes, unsigned int seed, int *part, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int m = n / 2;

    int *D = (int *)malloc(n * sizeof(int));
    int *locked = (int *)malloc(n * sizeof(int));
    int *swap_a = (int *)malloc(m * sizeof(int));
    int *swap_b = (int *)malloc(m * sizeof(int));
    int *gains  = (int *)malloc(m * sizeof(int));

    int start_a = rank * n / size;
    int end_a = (rank + 1) * n / size;

    for (int pass = 0; pass < max_passes; pass++) {
        int *local_D = (int *)calloc(n, sizeof(int));

        int start_v = rank * n / size;
        int end_v = (rank + 1) * n / size;

        for (int i = start_v; i < end_v; i++) {
            int I_v = 0, E_v = 0;
            for (int j = 0; j < n; j++) {
                if (i != j) {
                    int w = get_edge_weight(i, j, seed);
                    if (part[i] == part[j]) I_v += w;
                    else E_v += w;
                }
            }
            local_D[i] = E_v - I_v;
        }

        MPI_Allreduce(local_D, D, n, MPI_INT, MPI_SUM, comm);
        free(local_D);

        for (int i = 0; i < n; i++) locked[i] = 0;

        for (int step = 0; step < m; step++) {
            struct {
                int gain;
                int pair_code;
            } local_max, global_max;

            local_max.gain = -INF;
            local_max.pair_code = -1;

            for (int a = start_a; a < end_a; a++) {
                if (part[a] == 0 && !locked[a]) {
                    for (int b = 0; b < n; b++) {
                        if (part[b] == 1 && !locked[b]) {
                            int g = D[a] + D[b] - 2 * get_edge_weight(a, b, seed);
                            if (g > local_max.gain) {
                                local_max.gain = g;
                                local_max.pair_code = a * n + b;
                            }
                        }
                    }
                }
            }

            MPI_Allreduce(&local_max, &global_max, 1, MPI_2INT, MPI_MAXLOC, comm);

            if (global_max.pair_code < 0) break;

            int best_a = global_max.pair_code / n;
            int best_b = global_max.pair_code % n;
            int best_g = global_max.gain;

            locked[best_a] = 1;
            locked[best_b] = 1;
            swap_a[step] = best_a;
            swap_b[step] = best_b;
            gains[step] = best_g;

            for (int x = 0; x < n; x++) {
                if (!locked[x]) {
                    if (part[x] == 0) {
                        D[x] += 2 * get_edge_weight(x, best_a, seed) - 2 * get_edge_weight(x, best_b, seed);
                    } else {
                        D[x] += 2 * get_edge_weight(x, best_b, seed) - 2 * get_edge_weight(x, best_a, seed);
                    }
                }
            }
        }

        int best_k = -1, max_cum_gain = 0, cum_gain = 0;
        for (int k = 0; k < m; k++) {
            cum_gain += gains[k];
            if (cum_gain > max_cum_gain) {
                max_cum_gain = cum_gain;
                best_k = k;
            }
        }

        if (max_cum_gain > 0 && best_k != -1) {
            for (int k = 0; k <= best_k; k++) {
                part[swap_a[k]] = 1;
                part[swap_b[k]] = 0;
            }
        } else {
            break;
        }
    }

    long long final_cut = compute_cut_size(n, part, seed);

    free(D); free(locked);
    free(swap_a); free(swap_b); free(gains);

    return final_cut;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    unsigned int seed = 42;

    int test_n = 100;
    int *test_part = (int *)malloc(test_n * sizeof(int));
    for (int i = 0; i < test_n / 2; i++) test_part[i] = 0;
    for (int i = test_n / 2; i < test_n; i++) test_part[i] = 1;

    long long init_cut = compute_cut_size(test_n, test_part, seed);
    long long opt_cut = kernighan_lin_parallel(test_n, 5, seed, test_part, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("=================================================================\n");
        printf("ВЕРИФИКАЦИЯ АЛГОРИТМА КЕРНИГАНА-ЛИНА (N = %d, процессов = %d)\n", test_n, size);
        printf("  Начальный вес разреза:      %lld\n", init_cut);
        printf("  Оптимизированный разрез:    %lld\n", opt_cut);
        printf("  Абсолютное улучшение:       %lld\n", init_cut - opt_cut);
        printf("  Относительное улучшение:    %.2f%%\n", (double)(init_cut - opt_cut) / init_cut * 100.0);
        if (opt_cut < init_cut) {
            printf("  Результат проверки: УСПЕХ [OK] - вес разреза строго уменьшен!\n");
        } else {
            printf("  Результат проверки: ПРЕДУПРЕЖДЕНИЕ - оптимум уже был достигнут.\n");
        }
        printf("=================================================================\n\n");
    }
    free(test_part);

    int sizes[] = {100, 200, 400, 800};
    int num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    if (rank == 0) {
        printf("ИССЛЕДОВАНИЕ МАСШТАБИРУЕМОСТИ АЛГОРИТМА КЕРНИГАНА-ЛИНА\n");
        printf("-----------------------------------------------------------------\n");
        printf("Вершин (N) | Процессов (p) | Время (с)   | Итоговый разрез\n");
        printf("-----------+---------------+-------------+-----------------------\n");
    }

    for (int s = 0; s < num_sizes; s++) {
        int n = sizes[s];
        int *part = (int *)malloc(n * sizeof(int));
        for (int i = 0; i < n / 2; i++) part[i] = 0;
        for (int i = n / 2; i < n; i++) part[i] = 1;

        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        long long cut = kernighan_lin_parallel(n, 3, seed, part, MPI_COMM_WORLD);
        MPI_Barrier(MPI_COMM_WORLD);
        double t1 = MPI_Wtime();

        free(part);

        if (rank == 0) {
            printf("%10d | %13d | %11.6f | %lld\n", n, size, t1 - t0, cut);
        }
    }

    if (rank == 0) {
        printf("-----------------------------------------------------------------\n");
    }

    MPI_Finalize();
    return 0;
}
