#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/resource.h>
#include <mpi.h>

#define M 20000
#define N 20000
#define K 100

static long get_max_rss_kb(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss;
}

static inline double elem_A(int i, int j) {
    return (double)((i * 131u + j * 17u) % 1000) / 1000.0;
}

static inline double elem_b(int j) {
    return (double)((j * 53u + 7u) % 1000) / 1000.0;
}

static void multiply_serial(int m, int n, double *c) {
    double *b = (double *)malloc((size_t)n * sizeof(double));
    for (int j = 0; j < n; j++) b[j] = elem_b(j);

    for (int i = 0; i < m; i++) {
        double sum = 0.0;
        for (int j = 0; j < n; j++) {
            sum += elem_A(i, j) * b[j];
        }
        c[i] = sum;
    }
    free(b);
}

static void run_row_striped(int m, int n, int k, int rank, int size,
                            double *A_buf, double *b, double *c,
                            int *recvcounts, int *displs) {
    int num_strips = (m + k - 1) / k;
    int s_begin = (num_strips * rank) / size;
    int s_end = (num_strips * (rank + 1)) / size;
    int i_begin = s_begin * k;
    int i_end = s_end * k;
    if (i_begin > m) i_begin = m;
    if (i_end > m) i_end = m;
    int local_m = i_end - i_begin;

    for (int i = 0; i < local_m; i++) {
        double *row = A_buf + (size_t)i * n;
        for (int j = 0; j < n; j++) {
            row[j] = elem_A(i_begin + i, j);
        }
    }

    double *c_loc = (double *)malloc((size_t)(local_m > 0 ? local_m : 1) * sizeof(double));

    for (int r = 0; r < size; r++) {
        int sb = (num_strips * r) / size;
        int se = (num_strips * (r + 1)) / size;
        int ib = sb * k;
        int ie = se * k;
        if (ib > m) ib = m;
        if (ie > m) ie = m;
        recvcounts[r] = ie - ib;
        displs[r] = ib;
    }

    for (int i = 0; i < local_m; i++) {
        const double *row = A_buf + (size_t)i * n;
        double sum = 0.0;
        for (int j = 0; j < n; j++) {
            sum += row[j] * b[j];
        }
        c_loc[i] = sum;
    }

    MPI_Allgatherv(c_loc, local_m, MPI_DOUBLE, c, recvcounts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
    free(c_loc);
}

static void compute_row_striped_only(int local_m, int n, const double *A_loc, const double *b,
                                     double *c_loc, double *c, const int *recvcounts, const int *displs) {
    for (int i = 0; i < local_m; i++) {
        const double *row = A_loc + (size_t)i * n;
        double sum = 0.0;
        for (int j = 0; j < n; j++) {
            sum += row[j] * b[j];
        }
        c_loc[i] = sum;
    }
    MPI_Allgatherv(c_loc, local_m, MPI_DOUBLE, c, recvcounts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
}

static void compute_col_striped_only(int m, int local_n, const double *A_loc, const double *b_loc,
                                     double *c_loc, double *c) {
    for (int i = 0; i < m; i++) {
        const double *row = A_loc + (size_t)i * local_n;
        double sum = 0.0;
        for (int j = 0; j < local_n; j++) {
            sum += row[j] * b_loc[j];
        }
        c_loc[i] = sum;
    }
    MPI_Reduce(c_loc, c, m, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
}

static void compute_blocked_only(int local_m, int local_n, int k, const double *A_loc, const double *b_loc,
                                 double *c_loc, double *c_row, double *c,
                                 MPI_Comm row_comm, int col_rank,
                                 int row_rank, const int *recvcounts, const int *displs,
                                 MPI_Comm col_comm) {
    for (int i = 0; i < local_m; i++) c_loc[i] = 0.0;

    for (int bi = 0; bi < local_m; bi += k) {
        int i_end = (bi + k < local_m) ? bi + k : local_m;
        for (int bj = 0; bj < local_n; bj += k) {
            int j_end = (bj + k < local_n) ? bj + k : local_n;
            for (int i = bi; i < i_end; i++) {
                const double *row = A_loc + (size_t)i * local_n;
                double sum = 0.0;
                for (int j = bj; j < j_end; j++) {
                    sum += row[j] * b_loc[j];
                }
                c_loc[i] += sum;
            }
        }
    }

    MPI_Reduce(c_loc, c_row, local_m, MPI_DOUBLE, MPI_SUM, 0, row_comm);
    if (col_rank == 0) {
        MPI_Gatherv(c_row, local_m, MPI_DOUBLE, c, recvcounts, displs, MPI_DOUBLE, 0, col_comm);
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

static void benchmark_all(int m, int n, int k, int rank, int size, int reps, int verify_only) {
    double *b = (double *)malloc((size_t)n * sizeof(double));
    for (int j = 0; j < n; j++) b[j] = elem_b(j);

    double *c = (double *)malloc((size_t)m * sizeof(double));
    double *c_ref = NULL;
    if (verify_only && rank == 0) {
        c_ref = (double *)malloc((size_t)m * sizeof(double));
        multiply_serial(m, n, c_ref);
    }

    int *recvcounts = (int *)malloc((size_t)size * sizeof(int));
    int *displs = (int *)malloc((size_t)size * sizeof(int));

    double t_row = 0.0, t_col = 0.0, t_blk = 0.0;

    /* 1. По строкам */
    {
        int num_strips = (m + k - 1) / k;
        int sb = (num_strips * rank) / size;
        int se = (num_strips * (rank + 1)) / size;
        int ib = sb * k;
        int ie = se * k;
        if (ib > m) ib = m;
        if (ie > m) ie = m;
        int local_m = ie - ib;

        for (int r = 0; r < size; r++) {
            int rsb = (num_strips * r) / size;
            int rse = (num_strips * (r + 1)) / size;
            int rib = rsb * k;
            int rie = rse * k;
            if (rib > m) rib = m;
            if (rie > m) rie = m;
            recvcounts[r] = rie - rib;
            displs[r] = rib;
        }

        double *A_loc = (double *)malloc((size_t)(local_m > 0 ? local_m : 1) * n * sizeof(double));
        double *c_loc = (double *)malloc((size_t)(local_m > 0 ? local_m : 1) * sizeof(double));
        for (int i = 0; i < local_m; i++) {
            double *row = A_loc + (size_t)i * n;
            for (int j = 0; j < n; j++) row[j] = elem_A(ib + i, j);
        }

        compute_row_striped_only(local_m, n, A_loc, b, c_loc, c, recvcounts, displs);
        if (verify_only && rank == 0) {
            printf("  MPI Row-striped max diff: %.3e\n", max_diff(c_ref, c, m));
        }

        for (int r = 0; r < reps; r++) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            compute_row_striped_only(local_m, n, A_loc, b, c_loc, c, recvcounts, displs);
            MPI_Barrier(MPI_COMM_WORLD);
            t_row += MPI_Wtime() - t0;
        }
        t_row /= reps;

        free(A_loc);
        free(c_loc);
    }

    /* 2. По столбцам */
    {
        int num_strips = (n + k - 1) / k;
        int sb = (num_strips * rank) / size;
        int se = (num_strips * (rank + 1)) / size;
        int jb = sb * k;
        int je = se * k;
        if (jb > n) jb = n;
        if (je > n) je = n;
        int local_n = je - jb;

        double *A_loc = (double *)malloc((size_t)m * (local_n > 0 ? local_n : 1) * sizeof(double));
        double *b_loc = (double *)malloc((size_t)(local_n > 0 ? local_n : 1) * sizeof(double));
        double *c_loc = (double *)malloc((size_t)m * sizeof(double));

        for (int i = 0; i < m; i++) {
            double *row = A_loc + (size_t)i * local_n;
            for (int j = 0; j < local_n; j++) row[j] = elem_A(i, jb + j);
        }
        for (int j = 0; j < local_n; j++) b_loc[j] = b[jb + j];

        compute_col_striped_only(m, local_n, A_loc, b_loc, c_loc, c);
        if (verify_only && rank == 0) {
            printf("  MPI Col-striped max diff: %.3e\n", max_diff(c_ref, c, m));
        }

        for (int r = 0; r < reps; r++) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            compute_col_striped_only(m, local_n, A_loc, b_loc, c_loc, c);
            MPI_Barrier(MPI_COMM_WORLD);
            t_col += MPI_Wtime() - t0;
        }
        t_col /= reps;

        free(A_loc);
        free(b_loc);
        free(c_loc);
    }

    /* 3. Блочное разбиение */
    {
        int dims[2] = {0, 0};
        MPI_Dims_create(size, 2, dims);
        int pr = dims[0], pc = dims[1];
        int row_rank = rank / pc;
        int col_rank = rank % pc;

        MPI_Comm row_comm, col_comm;
        MPI_Comm_split(MPI_COMM_WORLD, row_rank, col_rank, &row_comm);
        MPI_Comm_split(MPI_COMM_WORLD, col_rank, row_rank, &col_comm);

        int blocks_i = (m + k - 1) / k;
        int blocks_j = (n + k - 1) / k;

        int bi_b = (blocks_i * row_rank) / pr;
        int bi_e = (blocks_i * (row_rank + 1)) / pr;
        int bj_b = (blocks_j * col_rank) / pc;
        int bj_e = (blocks_j * (col_rank + 1)) / pc;

        int ib = bi_b * k;
        int ie = bi_e * k;
        if (ib > m) ib = m;
        if (ie > m) ie = m;
        int jb = bj_b * k;
        int je = bj_e * k;
        if (jb > n) jb = n;
        if (je > n) je = n;

        int local_m = ie - ib;
        int local_n = je - jb;

        int *blk_rc = (int *)malloc((size_t)pr * sizeof(int));
        int *blk_disp = (int *)malloc((size_t)pr * sizeof(int));
        for (int rr = 0; rr < pr; rr++) {
            int rbib = (blocks_i * rr) / pr;
            int rbie = (blocks_i * (rr + 1)) / pr;
            int rib = rbib * k;
            int rie = rbie * k;
            if (rib > m) rib = m;
            if (rie > m) rie = m;
            blk_rc[rr] = rie - rib;
            blk_disp[rr] = rib;
        }

        double *A_loc = (double *)malloc((size_t)(local_m > 0 ? local_m : 1) * (local_n > 0 ? local_n : 1) * sizeof(double));
        double *b_loc = (double *)malloc((size_t)(local_n > 0 ? local_n : 1) * sizeof(double));
        double *c_loc = (double *)malloc((size_t)(local_m > 0 ? local_m : 1) * sizeof(double));
        double *c_row = (double *)malloc((size_t)(local_m > 0 ? local_m : 1) * sizeof(double));

        for (int i = 0; i < local_m; i++) {
            double *row = A_loc + (size_t)i * local_n;
            for (int j = 0; j < local_n; j++) row[j] = elem_A(ib + i, jb + j);
        }
        for (int j = 0; j < local_n; j++) b_loc[j] = b[jb + j];

        compute_blocked_only(local_m, local_n, k, A_loc, b_loc, c_loc, c_row, c,
                             row_comm, col_rank, row_rank, blk_rc, blk_disp, col_comm);
        if (verify_only && rank == 0) {
            printf("  MPI Blocked     max diff: %.3e\n\n", max_diff(c_ref, c, m));
        }

        for (int r = 0; r < reps; r++) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            compute_blocked_only(local_m, local_n, k, A_loc, b_loc, c_loc, c_row, c,
                                 row_comm, col_rank, row_rank, blk_rc, blk_disp, col_comm);
            MPI_Barrier(MPI_COMM_WORLD);
            t_blk += MPI_Wtime() - t0;
        }
        t_blk /= reps;

        free(A_loc); free(b_loc); free(c_loc); free(c_row);
        free(blk_rc); free(blk_disp);
        MPI_Comm_free(&row_comm);
        MPI_Comm_free(&col_comm);
    }

    if (!verify_only) {
        long local_rss = get_max_rss_kb();
        long total_rss = 0;
        long max_proc_rss = 0;
        MPI_Reduce(&local_rss, &total_rss, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_rss, &max_proc_rss, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            printf("MPI,%d,%.8f,%.8f,%.8f,%ld,%ld\n",
                   size, t_row, t_col, t_blk, total_rss, max_proc_rss);
        }
    }

    free(b); free(c);
    if (c_ref) free(c_ref);
    free(recvcounts); free(displs);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank == 0) {
        printf("MPI verification (400x400, %d processes):\n", size);
    }
    benchmark_all(400, 400, 32, rank, size, 1, 1);

    benchmark_all(M, N, K, rank, size, 3, 0);

    MPI_Finalize();
    return 0;
}
