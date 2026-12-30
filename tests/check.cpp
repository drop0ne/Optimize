#include "optimize.hpp"
#include "trials.h"
#include <cinttypes>
#include <limits>

using namespace optimize;

template<class E, class F> void expect(F fn) {
    try {
        fn();
    } catch (const E&) {
        return;
    }
    assert(false);
}

static void failures() {
    using Bad = std::invalid_argument;
    using Limit = std::length_error;
    using Range = std::overflow_error;
    constexpr double big = std::numeric_limits<double>::max();
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    expect<Limit>([] { Optimizer opt(0); });
    expect<Limit>([] { Optimizer opt(max_size + 1); });
    expect<Bad>([] { Optimizer opt(2, {static_cast<Method>(20)}); });
    expect<Bad>([] { Optimizer opt(2, {Method::gd, 0}); });
    expect<Bad>([] { Optimizer opt(2, {Method::adam, 0.1, nan}); });
    expect<Bad>([] { Optimizer opt(2, {Method::adam, 0.1, 0.9, 1}); });
    expect<Bad>([] { Optimizer opt(2, {Method::adam, 0.1, 0, 0, 0}); });
    expect<Bad>([] { Optimizer opt(2, {Method::adam, 0.1, 0, 0, 1, 0.1}); });
    expect<Bad>([] { Optimizer opt(2, {Method::adamw, 1, 0, 0, 1, 2}); });
    expect<Bad>([] { Optimizer opt(2, {Method::adamw, 1, 0, 0, 1, 0, inf}); });
    expect<Bad>([] { Optimizer opt(State{{}, 0, {1}, {0}}); });
    expect<Bad>([] { Optimizer opt(State{{}, 1, {1}, {-1}}); });
    expect<Bad>([] { Optimizer opt(State{{}, 1, {inf}, {1}}); });
    expect<Bad>([] { Optimizer opt(State{{Method::sgd}, 1, {0}, {1}}); });
    expect<Limit>([] { Optimizer opt(State{{}, 0, {0}, {}}); });
    expect<Range>([] { Optimizer opt(State{{}, max_steps + 1, {0}, {0}}); });
    Optimizer full(State{{}, max_steps, {0}, {0}});
    expect<Range>([&] { full.step({1}, {1}); });
    assert(full.steps() == max_steps);
    Optimizer opt(2);
    const auto p = opt.step({1, 2}, {0, 1});
    const auto snap = opt.state();
    expect<Limit>([&] { opt.step(p, {1}); });
    expect<Limit>([&] { opt.step({}, p); });
    expect<Bad>([&] { opt.step({0, nan}, p); });
    expect<Bad>([&] { opt.step(p, {0, inf}); });
    expect<Range>([&] { opt.step(p, {2, big}); });
    assert(opt.steps() == 1 && opt.state().m == snap.m && opt.state().v == snap.v);
    assert(opt.step(p, p) == Optimizer(snap).step(p, p));
    Optimizer gd(2, {Method::gd, 2});
    expect<Range>([&] { gd.step(p, {1, big}); });
    assert(!gd.steps());
}

static void trial(const Trial& t) {
    const Config c{static_cast<Method>(t.method), t.lr, t.b1, t.b2, t.eps, t.decay, t.clip};
    Optimizer opt(t.n, c);
    Vector p(t.n), g(t.n);
    read_vector(t.n, p.data());
    unsigned seed = 19;
    const auto rounds = t.rounds ? t.rounds : SOLVE_ROUNDS;
    for (std::size_t k = 0; k < rounds; ++k) {
        gradient(&t, k, &seed, p.data(), g.data());
        p = opt.step(p, g);
        assert(opt.steps() == k + 1);
        if (opt.steps() == rounds / 2) opt = Optimizer(opt.state());
        if (t.rounds || opt.steps() == rounds) {
            const auto state = opt.state();
            std::printf("%" PRIu64, opt.steps());
            write_vector(t.n, p.data());
            write_vector(t.n, state.m.data());
            write_vector(t.n, state.v.data());
            std::putchar('\n');
        }
    }
}

static void bench() {
    Optimizer opt(BENCH_SIZE, {Method::adamw, 0.001, 0.9, 0.999, 1e-8, 0.01, 2});
    Vector p(BENCH_SIZE), g(BENCH_SIZE);
    for (std::size_t i = 0; i < BENCH_SIZE; ++i) g[i] = static_cast<double>(i % 11) - 5;
    for (int k = 0; k < BENCH_ROUNDS; ++k) p = opt.step(p, g);
    std::printf("%.17g\n", p[0]);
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
