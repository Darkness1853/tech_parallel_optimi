#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/resource.h>
#include <omp.h>

#define M 20000
#define N 20000
#define K 100

static long get_max_rss_kb(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss;
}

static void init_data(double *A, double *b, int m, int n) {
    for (int i = 0; i < m; i++) {
        double *row = A + (size_t)i * n;
        for (int j = 0; j < n; j++) {
            row[j] = (double)((i * 131u + j * 17u) % 1000) / 1000.0;
        }
    }
    for (int j = 0; j < n; j++) {
        b[j] = (double)((j * 53u + 7u) % 1000) / 1000.0;
    }
}

static void multiply_serial(const double *A, const double *b, double *c, int m, int n) {
    for (int i = 0; i < m; i++) {
        const double *row = A + (size_t)i * n;
        double sum = 0.0;
        for (int j = 0; j < n; j++) {
            sum += row[j] * b[j];
        }
        c[i] = sum;
    }
}

static void multiply_row_striped(const double *A, const double *b, double *c, int m, int n, int k) {
    #pragma omp parallel
    {
        int nth = omp_get_num_threads();
        int tid = omp_get_thread_num();
        int num_strips = (m + k - 1) / k;

        for (int strip = tid; strip < num_strips; strip += nth) {
            int i_begin = strip * k;
            int i_end = (i_begin + k < m) ? i_begin + k : m;

            for (int i = i_begin; i < i_end; i++) {
                const double *row = A + (size_t)i * n;
                double sum = 0.0;
                for (int j = 0; j < n; j++) {
                    sum += row[j] * b[j];
                }
                c[i] = sum;
            }
        }
    }
}

static void multiply_col_striped(const double *A, const double *b, double *c, int m, int n, int k) {
    for (int i = 0; i < m; i++) c[i] = 0.0;

    #pragma omp parallel
    {
        int nth = omp_get_num_threads();
        int tid = omp_get_thread_num();
        int num_strips = (n + k - 1) / k;
        double *c_local = (double *)calloc((size_t)m, sizeof(double));

        for (int strip = tid; strip < num_strips; strip += nth) {
            int j_begin = strip * k;
            int j_end = (j_begin + k < n) ? j_begin + k : n;

            for (int i = 0; i < m; i++) {
                const double *row = A + (size_t)i * n;
                double sum = 0.0;
                for (int j = j_begin; j < j_end; j++) {
                    sum += row[j] * b[j];
                }
                c_local[i] += sum;
            }
        }

        #pragma omp critical
        {
            for (int i = 0; i < m; i++) {
                c[i] += c_local[i];
            }
        }
        free(c_local);
    }
}

static void multiply_blocked(const double *A, const double *b, double *c, int m, int n, int k) {
    for (int i = 0; i < m; i++) c[i] = 0.0;

    #pragma omp parallel
    {
        int nth = omp_get_num_threads();
        int tid = omp_get_thread_num();
        int blocks_i = (m + k - 1) / k;
        int blocks_j = (n + k - 1) / k;
        int total_blocks = blocks_i * blocks_j;
        double *c_local = (double *)calloc((size_t)m, sizeof(double));

        for (int blk = tid; blk < total_blocks; blk += nth) {
            int bi = blk / blocks_j;
            int bj = blk % blocks_j;
            int i_begin = bi * k;
            int i_end = (i_begin + k < m) ? i_begin + k : m;
            int j_begin = bj * k;
            int j_end = (j_begin + k < n) ? j_begin + k : n;

            for (int i = i_begin; i < i_end; i++) {
                const double *row = A + (size_t)i * n;
                double sum = 0.0;
                for (int j = j_begin; j < j_end; j++) {
                    sum += row[j] * b[j];
                }
                c_local[i] += sum;
            }
        }

        #pragma omp critical
        {
            for (int i = 0; i < m; i++) {
                c[i] += c_local[i];
            }
        }
        free(c_local);
    }
}

static double max_diff(const double *x, const double *y, int m) {
    double d = 0.0;
    for (int i = 0; i < m; i++) {
        double v = fabs(x[i] - y[i]);
        if (v > d) d = v;
    }
    return d;
}

static void verify_correctness(void) {
    int tm = 400, tn = 400, tk = 32;
    double *A = (double *)malloc((size_t)tm * tn * sizeof(double));
    double *b = (double *)malloc((size_t)tn * sizeof(double));
    double *cs = (double *)malloc((size_t)tm * sizeof(double));
    double *c1 = (double *)malloc((size_t)tm * sizeof(double));
    double *c2 = (double *)malloc((size_t)tm * sizeof(double));
    double *c3 = (double *)malloc((size_t)tm * sizeof(double));

    init_data(A, b, tm, tn);
    multiply_serial(A, b, cs, tm, tn);

    omp_set_num_threads(4);
    multiply_row_striped(A, b, c1, tm, tn, tk);
    multiply_col_striped(A, b, c2, tm, tn, tk);
    multiply_blocked(A, b, c3, tm, tn, tk);

    printf("OpenMP verification (400x400, 4 threads):\n");
    printf("  Row-striped max diff: %.3e\n", max_diff(cs, c1, tm));
    printf("  Col-striped max diff: %.3e\n", max_diff(cs, c2, tm));
    printf("  Blocked     max diff: %.3e\n\n", max_diff(cs, c3, tm));

    free(A); free(b); free(cs); free(c1); free(c2); free(c3);
}

int main(void) {
    verify_correctness();

    double *A = (double *)malloc((size_t)M * N * sizeof(double));
    double *b = (double *)malloc((size_t)N * sizeof(double));
    double *c = (double *)malloc((size_t)M * sizeof(double));
    if (!A || !b || !c) {
        fprintf(stderr, "Memory allocation failed\n");
        return 1;
    }

    init_data(A, b, M, N);

    int threads[] = {1, 2, 4, 8};
    int num = sizeof(threads) / sizeof(threads[0]);
    int reps = 3;

    FILE *fp = fopen("results_omp.csv", "w");
    if (!fp) return 1;
    fprintf(fp, "threads,row_s,col_s,blk_s,rss_kb\n");

    printf("OpenMP Benchmark (M=%d, N=%d, K=%d):\n", M, N, K);
    printf("| Потоки | По строкам | По столбцам | Блочное  | MaxRSS (MB) |\n");
    printf("|--------|------------|-------------|----------|-------------|\n");

    for (int k = 0; k < num; k++) {
        int p = threads[k];
        omp_set_num_threads(p);

        multiply_row_striped(A, b, c, M, N, K);
        multiply_col_striped(A, b, c, M, N, K);
        multiply_blocked(A, b, c, M, N, K);

        double t_row = 0.0, t_col = 0.0, t_blk = 0.0;
        for (int r = 0; r < reps; r++) {
            double t0 = omp_get_wtime();
            multiply_row_striped(A, b, c, M, N, K);
            t_row += omp_get_wtime() - t0;

            t0 = omp_get_wtime();
            multiply_col_striped(A, b, c, M, N, K);
            t_col += omp_get_wtime() - t0;

            t0 = omp_get_wtime();
            multiply_blocked(A, b, c, M, N, K);
            t_blk += omp_get_wtime() - t0;
        }
        t_row /= reps;
        t_col /= reps;
        t_blk /= reps;

        long rss_kb = get_max_rss_kb();
        printf("| %6d | %10.6f | %11.6f | %8.6f | %11.2f |\n",
               p, t_row, t_col, t_blk, rss_kb / 1024.0);
        fprintf(fp, "%d,%.8f,%.8f,%.8f,%ld\n", p, t_row, t_col, t_blk, rss_kb);
        fflush(fp);
    }

    fclose(fp);
    free(A); free(b); free(c);
    return 0;
}
