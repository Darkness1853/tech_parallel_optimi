#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define N_SIZE       4000     
#define MAXIT        20000
#define TOL          1e-10
#define REPEATS      5

static double now_sec(void) { return omp_get_wtime(); }

static void matvec(double *A, double *x, double *y, int n) {
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        double *row = A + (size_t)i * n;
        for (int j = 0; j < n; ++j) s += row[j] * x[j];
        y[i] = s;
    }
}
static double dot(double *a, double *b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
static void axpy(double alpha, double *x, double *y, int n) {
    for (int i = 0; i < n; ++i) y[i] += alpha * x[i];
}
static void copy_vec(double *dst, double *src, int n) {
    for (int i = 0; i < n; ++i) dst[i] = src[i];
}
static void scale_vec(double alpha, double *x, int n) {
    for (int i = 0; i < n; ++i) x[i] *= alpha;
}

static void matvec_omp(double *A, double *x, double *y, int n) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        double *row = A + (size_t)i * n;
        for (int j = 0; j < n; ++j) s += row[j] * x[j];
        y[i] = s;
    }
}
static double dot_omp(double *a, double *b, int n) {
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static)
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
static void axpy_omp(double alpha, double *x, double *y, int n) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) y[i] += alpha * x[i];
}
static void copy_vec_omp(double *dst, double *src, int n) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) dst[i] = src[i];
}
static void scale_vec_omp(double alpha, double *x, int n) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) x[i] *= alpha;
}

static void build_spd(double *A, double *b, double *x0, int n) {
    for (size_t k = 0; k < (size_t)n * n; ++k) A[k] = 0.0;
    for (int i = 0; i < n; ++i) {
        A[(size_t)i * n + i] = 4.0;
        if (i + 1 < n) {
            A[(size_t)i * n + (i + 1)] = -1.0;
            A[(size_t)(i + 1) * n + i] = -1.0;
        }
        b[i] = 1.0;
        x0[i] = 0.0;
    }
}

typedef struct {
    double init;
    double matvec;
    double dot;
    double axpy;
    double scale;
} prof_t;

static int cgs_seq(double *A, double *b, double *x, int n, int maxit, double tol,
                   prof_t *pr, int *iters_out) {
    double *r   = malloc(sizeof(double) * n);
    double *p   = malloc(sizeof(double) * n);
    double *Ap  = malloc(sizeof(double) * n);
    double *tmp = malloc(sizeof(double) * n);
    if (!r || !p || !Ap || !tmp) return -1;

    double t0, t1;

    t0 = now_sec();
    matvec(A, x, tmp, n);
    for (int i = 0; i < n; ++i) r[i] = b[i] - tmp[i];
    copy_vec(p, r, n);
    double rsold = dot(r, r, n);
    t1 = now_sec();
    pr->init += (t1 - t0);

    int it = 0;
    for (it = 0; it < maxit; ++it) {
        t0 = now_sec();
        matvec(A, p, Ap, n);
        t1 = now_sec(); pr->matvec += (t1 - t0);

        t0 = now_sec();
        double pAp = dot(p, Ap, n);
        t1 = now_sec(); pr->dot += (t1 - t0);

        double alpha = rsold / pAp;

        t0 = now_sec();
        axpy(alpha, p, x, n);
        axpy(-alpha, Ap, r, n);
        t1 = now_sec(); pr->axpy += (t1 - t0);

        t0 = now_sec();
        double rsnew = dot(r, r, n);
        t1 = now_sec(); pr->dot += (t1 - t0);

        if (sqrt(rsnew) < tol) { ++it; break; }

        double beta = rsnew / rsold;
        t0 = now_sec();
        scale_vec(beta, p, n);
        t1 = now_sec(); pr->scale += (t1 - t0);

        t0 = now_sec();
        axpy(1.0, r, p, n);
        t1 = now_sec(); pr->axpy += (t1 - t0);

        rsold = rsnew;
    }
    *iters_out = it;

    free(r); free(p); free(Ap); free(tmp);
    return 0;
}

static int cgs_omp(double *A, double *b, double *x, int n, int maxit, double tol,
                   prof_t *pr, int *iters_out) {
    double *r   = malloc(sizeof(double) * n);
    double *p   = malloc(sizeof(double) * n);
    double *Ap  = malloc(sizeof(double) * n);
    double *tmp = malloc(sizeof(double) * n);
    if (!r || !p || !Ap || !tmp) return -1;

    double t0, t1;

    t0 = now_sec();
    matvec_omp(A, x, tmp, n);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) r[i] = b[i] - tmp[i];
    copy_vec_omp(p, r, n);
    double rsold = dot_omp(r, r, n);
    t1 = now_sec();
    pr->init += (t1 - t0);

    int it = 0;
    for (it = 0; it < maxit; ++it) {
        t0 = now_sec();
        matvec_omp(A, p, Ap, n);
        t1 = now_sec(); pr->matvec += (t1 - t0);

        t0 = now_sec();
        double pAp = dot_omp(p, Ap, n);
        t1 = now_sec(); pr->dot += (t1 - t0);

        double alpha = rsold / pAp;

        t0 = now_sec();
        axpy_omp(alpha, p, x, n);
        axpy_omp(-alpha, Ap, r, n);
        t1 = now_sec(); pr->axpy += (t1 - t0);

        t0 = now_sec();
        double rsnew = dot_omp(r, r, n);
        t1 = now_sec(); pr->dot += (t1 - t0);

        if (sqrt(rsnew) < tol) { ++it; break; }

        double beta = rsnew / rsold;
        t0 = now_sec();
        scale_vec_omp(beta, p, n);
        t1 = now_sec(); pr->scale += (t1 - t0);

        t0 = now_sec();
        axpy_omp(1.0, r, p, n);
        t1 = now_sec(); pr->axpy += (t1 - t0);

        rsold = rsnew;
    }
    *iters_out = it;

    free(r); free(p); free(Ap); free(tmp);
    return 0;
}

static double geo_mean(double *v, int m) {
    double s = 0.0;
    for (int i = 0; i < m; ++i) s += log(v[i]);
    return exp(s / (double)m);
}

int main(void) {
    int n = N_SIZE;
    int maxit = MAXIT;
    double tol = TOL;
    int threads_list[] = {1, 2, 4, 8};
    int n_threads = (int)(sizeof(threads_list) / sizeof(threads_list[0]));

    printf("n = %d, maxit = %d, repeats = %d\n", n, maxit, REPEATS);

    double *A  = malloc(sizeof(double) * (size_t)n * n);
    double *b  = malloc(sizeof(double) * n);
    double *x0 = malloc(sizeof(double) * n);
    double *x  = malloc(sizeof(double) * n);
    if (!A || !b || !x0 || !x) return 1;

    build_spd(A, b, x0, n);

    FILE *csv = fopen("results.csv", "w");
    if (!csv) return 1;
    fprintf(csv,
        "mode,threads,run,time_total,time_init,time_matvec,time_dot,time_axpy,time_scale,iters\n");

    double times_total[REPEATS];
    double times_init[REPEATS];
    double times_mv[REPEATS];
    double times_dot[REPEATS];
    double times_axpy[REPEATS];
    double times_scale[REPEATS];

    for (int r = 0; r < REPEATS; ++r) {
        copy_vec(x, x0, n);
        prof_t pr = {0,0,0,0,0};
        int iters = 0;
        double t0 = now_sec();
        cgs_seq(A, b, x, n, maxit, tol, &pr, &iters);
        double t1 = now_sec();

        times_total[r] = t1 - t0;
        times_init[r]  = pr.init;
        times_mv[r]    = pr.matvec;
        times_dot[r]   = pr.dot;
        times_axpy[r]  = pr.axpy;
        times_scale[r] = pr.scale;

        fprintf(csv,
            "seq,1,%d,%.10f,%.10f,%.10f,%.10f,%.10f,%.10f,%d\n",
            r+1, times_total[r], times_init[r], times_mv[r],
            times_dot[r], times_axpy[r], times_scale[r], iters);
        printf("seq   run %d: total=%.6f s, iters=%d\n", r+1, times_total[r], iters);
    }
    double gm_seq_total = geo_mean(times_total, REPEATS);
    double gm_seq_mv    = geo_mean(times_mv,    REPEATS);
    double gm_seq_dot   = geo_mean(times_dot,   REPEATS);
    double gm_seq_axpy  = geo_mean(times_axpy,  REPEATS);
    printf("seq  Среднее геометрическое: total=%.6f  matvec=%.6f  dot=%.6f  axpy=%.6f\n\n",
           gm_seq_total, gm_seq_mv, gm_seq_dot, gm_seq_axpy);

    for (int ti = 0; ti < n_threads; ++ti) {
        int nt = threads_list[ti];
        omp_set_num_threads(nt);

        for (int r = 0; r < REPEATS; ++r) {
            copy_vec(x, x0, n);
            prof_t pr = {0,0,0,0,0};
            int iters = 0;
            double t0 = now_sec();
            cgs_omp(A, b, x, n, maxit, tol, &pr, &iters);
            double t1 = now_sec();

            times_total[r] = t1 - t0;
            times_init[r]  = pr.init;
            times_mv[r]    = pr.matvec;
            times_dot[r]   = pr.dot;
            times_axpy[r]  = pr.axpy;
            times_scale[r] = pr.scale;

            fprintf(csv,
                "omp,%d,%d,%.10f,%.10f,%.10f,%.10f,%.10f,%.10f,%d\n",
                nt, r+1, times_total[r], times_init[r], times_mv[r],
                times_dot[r], times_axpy[r], times_scale[r], iters);
            printf("omp %d run %d: total=%.6f s, iters=%d\n",
                   nt, r+1, times_total[r], iters);
        }
        double gtot  = geo_mean(times_total, REPEATS);
        double gmv   = geo_mean(times_mv,    REPEATS);
        double gdot  = geo_mean(times_dot,   REPEATS);
        double gaxpy = geo_mean(times_axpy,  REPEATS);
        printf("omp %d Среднее геометрическое: total=%.6f  matvec=%.6f  dot=%.6f  axpy=%.6f\n\n",
               nt, gtot, gmv, gdot, gaxpy);
    }

    fclose(csv);
    free(A); free(b); free(x0); free(x);
    return 0;
}