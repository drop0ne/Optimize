#include "optimize.h"
#include "trials.h"
#include <float.h>
#include <inttypes.h>

static void failures(void) {
    opt_config c = opt_defaults(), saved;
    opt_state *s = NULL;
    double p[] = {1, 2}, g[] = {0, 1}, m[2], v[2], copy_m[2], copy_v[2];
    uint64_t count = 0;
    assert(opt_create(NULL, 2, c) == OPT_INVALID);
    assert(opt_create(&s, 0, c) == OPT_INVALID);
    assert(opt_create(&s, SIZE_MAX, c) == OPT_LIMIT);
    assert(opt_create(&s, OPT_MAX_SIZE + 1u, c) == OPT_LIMIT);
    assert(opt_restore(&s, 2, c, 0, p, g) == OPT_INVALID);
    assert(opt_restore(&s, 2, c, OPT_MAX_STEPS + 1, p, g) == OPT_LIMIT);
    assert(opt_restore(&s, 2, c, 1, p, NULL) == OPT_INVALID);
    g[0] = -1;
    assert(opt_restore(&s, 2, c, 1, p, g) == OPT_INVALID);
    g[0] = NAN;
    assert(opt_restore(&s, 2, c, 1, g, p) == OPT_INVALID);
    g[0] = 0;
    c.method = OPT_GD;
    assert(opt_restore(&s, 2, c, 1, p, g) == OPT_INVALID);
    c.method = (opt_method)23;
    assert(opt_create(&s, 2, c) == OPT_INVALID);
    c = opt_defaults();
    c.decay = 0.2;
    assert(opt_create(&s, 2, c) == OPT_INVALID);
    c.method = OPT_ADAMW;
    c.decay = 1001;
    assert(opt_create(&s, 2, c) == OPT_INVALID);
    c = opt_defaults();
    c.clip = -1;
    assert(opt_create(&s, 2, c) == OPT_INVALID);
    c.clip = 0;
    c.beta1 = NAN;
    assert(opt_create(&s, 2, c) == OPT_INVALID);
    c = opt_defaults();
    c.beta2 = 1;
    assert(opt_create(&s, 2, c) == OPT_INVALID);
    c = opt_defaults();
    c.lr = INFINITY;
    assert(opt_create(&s, 2, c) == OPT_INVALID);
    c = opt_defaults();
    c.eps = 0;
    assert(opt_create(&s, 2, c) == OPT_INVALID);
    assert(!s);
    c = opt_defaults();
    assert(opt_create(&s, 2, c) == OPT_OK);
    assert(opt_create(&s, 2, c) == OPT_INVALID);
    assert(opt_step(NULL, 2, p, g, p) == OPT_INVALID);
    assert(opt_step(s, 2, p, NULL, p) == OPT_INVALID);
    assert(opt_step(s, 2, p, g, NULL) == OPT_INVALID);
    assert(opt_step(s, 1, p, g, p) == OPT_INVALID);
    assert(opt_step(s, 2, p, g, p) == OPT_OK);
    assert(opt_export(s, 1, &saved, &count, m, v) == OPT_INVALID);
    assert(opt_export(s, 2, &saved, &count, m, m) == OPT_INVALID);
    assert(opt_export(s, 2, &saved, &count, m, v) == OPT_OK && count == 1);
    const double original[] = {p[0], p[1]};
    g[0] = 1;
    g[1] = NAN;
    assert(opt_step(s, 2, p, g, p) == OPT_INVALID);
    g[1] = INFINITY;
    assert(opt_step(s, 2, g, p, p) == OPT_INVALID);
    g[1] = DBL_MAX;
    assert(opt_step(s, 2, p, g, p) == OPT_RANGE);
    assert(memcmp(p, original, sizeof(p)) == 0);
    assert(opt_export(s, 2, &saved, &count, copy_m, copy_v) == OPT_OK && count == 1);
    assert(memcmp(m, copy_m, sizeof(m)) == 0 && memcmp(v, copy_v, sizeof(v)) == 0);
    opt_destroy(s);
    s = NULL;
    assert(opt_restore(&s, 2, c, OPT_MAX_STEPS, m, v) == OPT_OK);
    assert(opt_step(s, 2, p, p, p) == OPT_LIMIT);
    opt_destroy(s);
    s = NULL;
    c.method = OPT_GD;
    c.lr = 2;
    assert(opt_create(&s, 2, c) == OPT_OK);
    double out[] = {7, 9};
    assert(opt_step(s, 2, p, g, out) == OPT_RANGE && out[0] == 7 && out[1] == 9);
    assert(opt_step(s, 2, p, p, out) == OPT_OK && out[0] == -p[0] && out[1] == -p[1]);
    opt_destroy(s);
    opt_destroy(NULL);
}

static void trial(Trial t) {
    opt_config c = {(opt_method)t.method, t.lr, t.b1, t.b2, t.eps, t.decay, t.clip};
    opt_state *s = NULL;
    double p[64], g[64], m[64], v[64];
    unsigned seed = 19;
    const size_t rounds = t.rounds ? t.rounds : SOLVE_ROUNDS;
    read_vector(t.n, p);
    assert(opt_create(&s, t.n, c) == OPT_OK);
    for (size_t k = 0; k < rounds; ++k) {
        gradient(&t, k, &seed, p, g);
        assert(opt_step(s, t.n, p, g, p) == OPT_OK);
        uint64_t steps;
        assert(opt_export(s, t.n, &c, &steps, m, v) == OPT_OK && steps == k + 1);
        if (steps == rounds / 2) {
            opt_destroy(s);
            s = NULL;
            assert(opt_restore(&s, t.n, c, steps, m, v) == OPT_OK);
        }
        if (t.rounds || steps == rounds) {
            printf("%" PRIu64, steps);
            write_vector(t.n, p);
            write_vector(t.n, m);
            write_vector(t.n, v);
            putchar('\n');
        }
    }
    opt_destroy(s);
}

static void bench(void) {
    opt_state *s = NULL;
    opt_config c = opt_defaults();
    c.method = OPT_ADAMW;
    c.decay = 0.01;
    c.clip = 2;
    double p[BENCH_SIZE] = {0}, g[BENCH_SIZE];
    for (size_t i = 0; i < BENCH_SIZE; ++i) g[i] = (double)(i % 11) - 5;
    assert(opt_create(&s, BENCH_SIZE, c) == OPT_OK);
    for (int k = 0; k < BENCH_ROUNDS; ++k)
        assert(opt_step(s, BENCH_SIZE, p, g, p) == OPT_OK);
    printf("%.17g\n", p[0]);
    opt_destroy(s);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--bench")) {
        bench();
        return 0;
    }
    failures();
    Trial t;
    while (read_trial(&t)) trial(t);
    return 0;
}
