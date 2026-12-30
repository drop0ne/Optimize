/* Optimize 0.1.0. C11 header only. Link with -lm where needed. */
#ifndef OPTIMIZE_V010_H
#define OPTIMIZE_V010_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define OPT_MAX_SIZE UINT32_C(1048576)
#define OPT_MAX_STEPS UINT64_C(9007199254740991)

typedef enum {
    OPT_GD, OPT_SGD, OPT_MOMENTUM, OPT_ADAGRAD, OPT_RMSPROP, OPT_ADAM, OPT_ADAMW
} opt_method;

typedef enum { OPT_OK, OPT_INVALID, OPT_LIMIT, OPT_RANGE, OPT_NOMEM } opt_status;

typedef struct {
    opt_method method;
    double lr, beta1, beta2, eps, decay, clip;
} opt_config;

/* Private. Use the functions below, never allocate or mutate fields directly.
   data holds m, v, staged parameters, staged m and staged v. */
typedef struct {
    opt_config cfg;
    uint64_t steps;
    size_t n;
    double data[];
} opt_state;

static inline opt_config opt_defaults(void) {
    const opt_config cfg = {OPT_ADAM, 0.001, 0.9, 0.999, 1e-8, 0.0, 0.0};
    return cfg;
}

static inline int opt_config_valid(opt_config c) {
    return c.method >= OPT_GD && c.method <= OPT_ADAMW &&
           isfinite(c.lr) && c.lr > 0.0 && isfinite(c.eps) && c.eps > 0.0 &&
           isfinite(c.beta1) && c.beta1 >= 0.0 && c.beta1 < 1.0 &&
           isfinite(c.beta2) && c.beta2 >= 0.0 && c.beta2 < 1.0 &&
           isfinite(c.clip) && c.clip >= 0.0 && isfinite(c.decay) && c.decay >= 0.0 &&
           (c.method == OPT_ADAMW || c.decay == 0.0) && c.lr * c.decay <= 1.0;
}

static inline int opt_moments_valid(opt_method method, uint64_t t, size_t n,
                                    const double *m, const double *v) {
    const int first = t && (method == OPT_MOMENTUM || method >= OPT_ADAM);
    const int second = t && method >= OPT_ADAGRAD;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(m[i]) || !isfinite(v[i]) || v[i] < 0.0 ||
            (!first && m[i] != 0.0) || (!second && v[i] != 0.0)) return 0;
    }
    return 1;
}

/* Pass the address of a null pointer. Success transfers ownership to *out. */
static inline opt_status opt_create(opt_state **out, size_t n, opt_config c) {
    if (!out || *out || !n || !opt_config_valid(c)) return OPT_INVALID;
    if (n > OPT_MAX_SIZE || n > (SIZE_MAX - sizeof(opt_state)) / sizeof(double) / 5u)
        return OPT_LIMIT;
    opt_state *s = malloc(sizeof(*s) + n * 5u * sizeof(double));
    if (!s) return OPT_NOMEM;
    s->cfg = c;
    s->n = n;
    s->steps = 0;
    for (size_t i = 0; i < 2u * n; ++i) s->data[i] = 0.0;
    *out = s;
    return OPT_OK;
}

static inline void opt_destroy(opt_state *s) {
    free(s);
}

static inline opt_status opt_restore(opt_state **out, size_t n, opt_config c,
                                     uint64_t steps, const double *m, const double *v) {
    if (!out || *out || !m || !v) return OPT_INVALID;
    if (steps > OPT_MAX_STEPS) return OPT_LIMIT;
    opt_state *s = NULL;
    const opt_status rc = opt_create(&s, n, c);
    if (rc != OPT_OK) return rc;
    if (!opt_moments_valid(c.method, steps, n, m, v)) {
        opt_destroy(s);
        return OPT_INVALID;
    }
    memcpy(s->data, m, n * sizeof(double));
    memcpy(s->data + n, v, n * sizeof(double));
    s->steps = steps;
    *out = s;
    return OPT_OK;
}

/* Supply disjoint outputs. m and v each need space for n doubles. */
static inline opt_status opt_export(const opt_state *s, size_t n, opt_config *cfg,
                                    uint64_t *steps, double *m, double *v) {
    if (!s || n != s->n || !cfg || !steps || !m || !v || m == v) return OPT_INVALID;
    *steps = s->steps;
    *cfg = s->cfg;
    memcpy(m, s->data, n * sizeof(double));
    memcpy(v, s->data + n, n * sizeof(double));
    return OPT_OK;
}

/* in, grad and out each span n doubles. out may equal in.
   Parameters and both moment vectors commit together after all checks. */
static inline opt_status opt_step(opt_state *s, size_t n, const double *in,
                                  const double *grad, double *out) {
    if (!s || !in || !grad || !out || n != s->n) return OPT_INVALID;
    if (s->steps >= OPT_MAX_STEPS) return OPT_LIMIT;
    const opt_config c = s->cfg;
    const uint64_t t = s->steps + 1u;
    const double *m = s->data, *v = m + n;
    double *p = s->data + 2u * n, *next_m = p + n, *next_v = next_m + n;
    double scale = 0.0, root = 1.0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(in[i]) || !isfinite(grad[i])) return OPT_INVALID;
        if (fabs(grad[i]) > scale) scale = fabs(grad[i]);
    }
    if (c.clip > 0.0 && scale > 0.0) {
        double ss = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double y = grad[i] / scale;
            ss += y * y;
        }
        root = sqrt(ss);
    }
    const int clipped = c.clip > 0.0 && scale > c.clip / root;
    const int adam = c.method == OPT_ADAM || c.method == OPT_ADAMW;
    const double corr1 = adam ? 1.0 - pow(c.beta1, (double)t) : 1.0;
    const double corr2 = adam ? 1.0 - pow(c.beta2, (double)t) : 1.0;
    const double shrink = 1.0 - c.lr * c.decay;
    for (size_t i = 0; i < n; ++i) {
        const double x = clipped ? (grad[i] / scale / root) * c.clip : grad[i];
        double direction = x;
        next_m[i] = m[i];
        next_v[i] = v[i];
        if (c.method == OPT_MOMENTUM) {
            next_m[i] = c.beta1 * m[i] + x;
            direction = next_m[i];
        } else if (c.method >= OPT_ADAGRAD) {
            const double square = x * x;
            next_v[i] = c.method == OPT_ADAGRAD ? v[i] + square :
                        c.beta2 * v[i] + (1.0 - c.beta2) * square;
            if (adam) next_m[i] = c.beta1 * m[i] + (1.0 - c.beta1) * x;
            const double first = adam ? next_m[i] / corr1 : x;
            const double denom = sqrt(next_v[i] / corr2) + c.eps;
            if (!isfinite(denom)) return OPT_RANGE;
            direction = first / denom;
        }
        p[i] = shrink * in[i] - c.lr * direction;
        if (!isfinite(p[i])) return OPT_RANGE;
    }
    memcpy(out, p, n * sizeof(double));
    memcpy(s->data, next_m, 2u * n * sizeof(double));
    s->steps = t;
    return OPT_OK;
}

#endif
