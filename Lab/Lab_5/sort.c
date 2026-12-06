#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static int is_sorted(const int *a, long n) {
    for (long i = 1; i < n; ++i) {
        if (a[i - 1] > a[i]) return 0;
    }
    return 1;
}

static void fill_random(int *a, long n, unsigned seed) {
    srand(seed);
    for (long i = 0; i < n; ++i) {
        a[i] = rand();
    }
}

static void sort_serial(int *a, long n) {
    for (long phase = 0; phase < n; ++phase) {
        if (phase & 1L) {
            for (long i = 1; i < n - 1; i += 2) {
                if (a[i] > a[i + 1]) {
                    int t = a[i]; a[i] = a[i + 1]; a[i + 1] = t;
                }
            }
        } else {
            for (long i = 0; i < n - 1; i += 2) {
                if (a[i] > a[i + 1]) {
                    int t = a[i]; a[i] = a[i + 1]; a[i + 1] = t;
                }
            }
        }
    }
}

static void sort_parallel(int *a, long n) {
    #pragma omp parallel default(none) shared(a, n)
    {
        for (long phase = 0; phase < n; ++phase) {
            if (phase & 1L) {
                #pragma omp for schedule(static)
                for (long i = 1; i < n - 1; i += 2) {
                    if (a[i] > a[i + 1]) {
                        int t = a[i]; a[i] = a[i + 1]; a[i + 1] = t;
                    }
                }
            } else {
                #pragma omp for schedule(static)
                for (long i = 0; i < n - 1; i += 2) {
                    if (a[i] > a[i + 1]) {
                        int t = a[i]; a[i] = a[i + 1]; a[i + 1] = t;
                    }
                }
            }
        }
    }
}

static void verify_correctness(void) {
    printf("==========================================================================================\n");
    printf("1. ПРОВЕРКА ПРАВИЛЬНОСТИ СОРТИРОВКИ\n");
    printf("==========================================================================================\n");

    int t1[] = {1, 3, 2, 4};
    sort_parallel(t1, 4);
    printf("  Тест 1 (краевой [1, 3, 2, 4]):              %s\n", is_sorted(t1, 4) ? "УСПЕХ [OK]" : "ОШИБКА [FAIL]");

    int t2[] = {9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
    sort_parallel(t2, 10);
    printf("  Тест 2 (обратный порядок):                  %s\n", is_sorted(t2, 10) ? "УСПЕХ [OK]" : "ОШИБКА [FAIL]");

    int t3[] = {5, 2, 8, 2, 5, 1, 9, 8, 2, 1};
    sort_parallel(t3, 10);
    printf("  Тест 3 (дубликаты элементов):               %s\n", is_sorted(t3, 10) ? "УСПЕХ [OK]" : "ОШИБКА [FAIL]");

    int t4[] = {1, 2, 3, 4, 5, 6, 7, 8};
    sort_parallel(t4, 8);
    printf("  Тест 4 (уже отсортированный):               %s\n", is_sorted(t4, 8) ? "УСПЕХ [OK]" : "ОШИБКА [FAIL]");

    const long test_n = 2000;
    int *t5 = (int *)malloc((size_t)test_n * sizeof(int));
    fill_random(t5, test_n, 42);
    sort_parallel(t5, test_n);
    printf("  Тест 5 (случайный массив N=2000):           %s\n", is_sorted(t5, test_n) ? "УСПЕХ [OK]" : "ОШИБКА [FAIL]");
    free(t5);

    printf("==========================================================================================\n\n");
}

static double bench_parallel(const int *src, long n, int threads, int repeats) {
    int *buf = (int *)malloc((size_t)n * sizeof(int));
    double best = 1e300;
    omp_set_num_threads(threads);

    for (int r = 0; r < repeats; ++r) {
        memcpy(buf, src, (size_t)n * sizeof(int));
        double t0 = omp_get_wtime();
        sort_parallel(buf, n);
        double t1 = omp_get_wtime();
        
        if (!is_sorted(buf, n)) {
            fprintf(stderr, "Критическая ошибка: массив длины %ld не отсортирован!\n", n);
            free(buf);
            exit(1);
        }

        if (t1 - t0 < best) best = t1 - t0;
    }
    free(buf);
    return best;
}

int main(int argc, char **argv) {
    verify_correctness();

    const long sizes[] = { 10000, 20000, 30000, 40000 };
    const int tlist[] = { 1, 2, 4, 8 };
    const int repeats = 3;
    double t[4];

    FILE *csv = fopen("results.csv", "w");
    if (csv) {
        fprintf(csv, "size,t1,t2,s2,t4,s4,t8,s8\n");
    }

    printf("2. РЕЗУЛЬТАТЫ ИССЛЕДОВАНИЯ МАСШТАБИРУЕМОСТИ\n");
    printf("------------------------------------------------------------------------------------------\n");
    printf("Количество       | 1 поток  |       2 потока      |        4 потока     |       8 потоков    \n");
    printf("элементов массива| время    | время    | ускорение| время    | ускорение| время    | ускорение\n");
    printf("-----------------+----------+----------+----------+----------+----------+----------+----------\n");

    for (int si = 0; si < 4; ++si) {
        long n = sizes[si];
        int *src = (int *)malloc((size_t)n * sizeof(int));
        fill_random(src, n, 12345);

        for (int k = 0; k < 4; ++k) {
            t[k] = bench_parallel(src, n, tlist[k], repeats);
        }

        double s2 = t[0] / t[1];
        double s4 = t[0] / t[2];
        double s8 = t[0] / t[3];

        printf("%16ld | %7.4f  | %7.4f  | %8.2f | %7.4f  | %8.2f | %7.4f  | %8.2f\n",
               n, 
               t[0], 
               t[1], s2, 
               t[2], s4, 
               t[3], s8);

        if (csv) {
            fprintf(csv, "%ld,%.6f,%.6f,%.4f,%.6f,%.4f,%.6f,%.4f\n",
                    n, t[0], t[1], s2, t[2], s4, t[3], s8);
        }

        free(src);
    }
    
    printf("------------------------------------------------------------------------------------------\n");

    if (csv) {
        fclose(csv);
        printf("\nРезультаты замеров сохранены в results.csv\n");
    }

    return 0;
}
