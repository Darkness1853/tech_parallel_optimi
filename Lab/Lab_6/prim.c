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

long long prim_serial(int n, unsigned int seed) {
    int *dist = (int *)malloc(n * sizeof(int));
    int *in_tree = (int *)calloc(n, sizeof(int));

    in_tree[0] = 1;
    dist[0] = 0;
    for (int i = 1; i < n; i++) {
        dist[i] = get_edge_weight(i, 0, seed);
    }

    long long total_weight = 0;
    for (int step = 1; step < n; step++) {
        int min_w = INF;
        int min_v = -1;
        for (int i = 0; i < n; i++) {
            if (!in_tree[i] && dist[i] < min_w) {
                min_w = dist[i];
                min_v = i;
            }
        }
        total_weight += min_w;
        in_tree[min_v] = 1;

        for (int i = 0; i < n; i++) {
            if (!in_tree[i]) {
                int w = get_edge_weight(i, min_v, seed);
                if (w < dist[i]) {
                    dist[i] = w;
                }
            }
        }
    }

    free(dist);
    free(in_tree);
    return total_weight;
}

long long prim_parallel(int n, int start_v, int end_v, int local_n, const int *A_loc, MPI_Comm comm) {
    int *dist = (int *)malloc(local_n * sizeof(int));
    int *in_tree = (int *)calloc(local_n, sizeof(int));

    for (int i = 0; i < local_n; i++) {
        int global_v = start_v + i;
        if (global_v == 0) {
            in_tree[i] = 1;
            dist[i] = 0;
        } else {
            dist[i] = A_loc[i * n + 0];
        }
    }

    long long total_weight = 0;

    for (int step = 1; step < n; step++) {
        struct {
            int weight;
            int vertex;
        } local_min, global_min;

        local_min.weight = INF;
        local_min.vertex = -1;

        for (int i = 0; i < local_n; i++) {
            if (!in_tree[i] && dist[i] < local_min.weight) {
                local_min.weight = dist[i];
                local_min.vertex = start_v + i;
            }
        }

        MPI_Allreduce(&local_min, &global_min, 1, MPI_2INT, MPI_MINLOC, comm);

        int u = global_min.vertex;
        total_weight += global_min.weight;

        if (u >= start_v && u < end_v) {
            in_tree[u - start_v] = 1;
        }

        for (int i = 0; i < local_n; i++) {
            if (!in_tree[i]) {
                int w = A_loc[i * n + u];
                if (w < dist[i]) {
                    dist[i] = w;
                }
            }
        }
    }

    free(dist);
    free(in_tree);
    return total_weight;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    unsigned int seed = 42;

    int test_n = 500;
    int t_start = rank * test_n / size;
    int t_end = (rank + 1) * test_n / size;
    int t_local_n = t_end - t_start;

    int *t_A_loc = (int *)malloc((size_t)t_local_n * test_n * sizeof(int));
    for (int i = 0; i < t_local_n; i++) {
        for (int j = 0; j < test_n; j++) {
            t_A_loc[i * test_n + j] = get_edge_weight(t_start + i, j, seed);
        }
    }

    long long par_w = prim_parallel(test_n, t_start, t_end, t_local_n, t_A_loc, MPI_COMM_WORLD);
    free(t_A_loc);

    if (rank == 0) {
        long long seq_w = prim_serial(test_n, seed);
        printf("=================================================================\n");
        printf("ВЕРИФИКАЦИЯ АЛГОРИТМА ПРИМА (N = %d, процессов = %d)\n", test_n, size);
        printf("  Вес МОД (последовательный): %lld\n", seq_w);
        printf("  Вес МОД (параллельный MPI): %lld\n", par_w);
        if (seq_w == par_w) {
            printf("  Результат проверки: УСПЕХ [OK] - веса остовов совпадают!\n");
        } else {
            printf("  Результат проверки: ОШИБКА [FAIL] - расхождение результатов!\n");
        }
        printf("=================================================================\n\n");
    }

    int sizes[] = {1000, 2000, 4000, 8000};
    int num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    if (rank == 0) {
        printf("ИССЛЕДОВАНИЕ МАСШТАБИРУЕМОСТИ АЛГОРИТМА ПРИМА\n");
        printf("-----------------------------------------------------------------\n");
        printf("Вершин (N) | Процессов (p) | Время (с)   | Вес МОД\n");
        printf("-----------+---------------+-------------+-----------------------\n");
    }

    for (int s = 0; s < num_sizes; s++) {
        int n = sizes[s];
        int start_v = rank * n / size;
        int end_v = (rank + 1) * n / size;
        int local_n = end_v - start_v;

        int *A_loc = (int *)malloc((size_t)local_n * n * sizeof(int));
        for (int i = 0; i < local_n; i++) {
            for (int j = 0; j < n; j++) {
                A_loc[i * n + j] = get_edge_weight(start_v + i, j, seed);
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        long long mst_w = prim_parallel(n, start_v, end_v, local_n, A_loc, MPI_COMM_WORLD);
        MPI_Barrier(MPI_COMM_WORLD);
        double t1 = MPI_Wtime();

        free(A_loc);

        if (rank == 0) {
            printf("%10d | %13d | %11.6f | %lld\n", n, size, t1 - t0, mst_w);
        }
    }

    if (rank == 0) {
        printf("-----------------------------------------------------------------\n");
    }

    MPI_Finalize();
    return 0;
}
