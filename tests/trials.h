/* Local test fixtures only. check.py writes bounded decimal inputs. */
#ifndef OPT_TRIALS_H
#define OPT_TRIALS_H

#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define BENCH_SIZE 512
#define BENCH_ROUNDS 4096
#define SOLVE_ROUNDS 800

typedef struct {
    unsigned method;
    size_t n, rounds;
    double lr, b1, b2, eps, decay, clip;
} Trial;

static int read_trial(Trial *t) {
    const int read = scanf("%u %zu %zu %lf %lf %lf %lf %lf %lf",
                           &t->method, &t->n, &t->rounds, &t->lr,
                           &t->b1, &t->b2, &t->eps, &t->decay, &t->clip);
    if (read == EOF) return 0;
    assert(read == 9 && t->method <= 6 && t->n > 0 && t->n <= 64);
    assert(t->rounds <= 4096 && (t->rounds || t->n == 2 || t->n == 3));
    return 1;
}

static void read_vector(size_t n, double *x) {
    for (size_t i = 0; i < n; ++i) assert(scanf("%lf", &x[i]) == 1);
}

static void write_vector(size_t n, const double *x) {
    for (size_t i = 0; i < n; ++i) printf(" %.17g", x[i]);
}

static void gradient(const Trial *t, size_t k, unsigned *seed, const double *p, double *g) {
    if (t->rounds) {
        read_vector(t->n, g);
        return;
    }
    if (t->n == 3) {
        /* Polynomial fit on two sampled observations per step. */
        g[0] = g[1] = g[2] = 0;
        for (int sample = 0; sample < 2; ++sample) {
            *seed = (*seed * 73u + 19u) % 997u;
            const double x = (double)(*seed % 3u) - 1.0;
            const double y = 2 * x * x - x + 3;
            const double d = (p[0] * x * x + p[1] * x + p[2] - y) * 0.5;
            g[0] += d * x * x;
            g[1] += d * x;
            g[2] += d;
        }
        return;
    }
    /* Two cyclic minibatches with the same optimum and different curvature. */
    const double scale = t->method != 1 ? 1.0 : (k % 2u ? 1.5 : 0.5);
    g[0] = scale * (p[0] - 1);
    g[1] = scale * 2 * (p[1] + 1);
}
#endif
