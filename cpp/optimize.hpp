// Optimize 0.1.0. C++17 header only.
#ifndef OPTIMIZE_V010_HPP
#define OPTIMIZE_V010_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace optimize {

inline constexpr std::size_t max_size = 1048576;
inline constexpr std::uint64_t max_steps = 9007199254740991ULL;
using Vector = std::vector<double>;

enum class Method { gd, sgd, momentum, adagrad, rmsprop, adam, adamw };

struct Config {
    Method method = Method::adam;
    double lr = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double eps = 1e-8;
    double decay = 0.0;
    double clip = 0.0;
};

struct State {
    Config config;
    std::uint64_t steps = 0;
    Vector m, v;
};

class Optimizer {
    State s_;

    static void validate(std::size_t n, const Config& c) {
        if (!n || n > max_size) throw std::length_error("invalid vector length");
        if (c.method < Method::gd || c.method > Method::adamw ||
            !std::isfinite(c.lr) || c.lr <= 0 || !std::isfinite(c.eps) || c.eps <= 0 ||
            !(0 <= c.beta1 && c.beta1 < 1) || !(0 <= c.beta2 && c.beta2 < 1) ||
            !std::isfinite(c.clip) || c.clip < 0 || !std::isfinite(c.decay) || c.decay < 0 ||
            (c.decay != 0 && c.method != Method::adamw) || c.lr * c.decay > 1)
            throw std::invalid_argument("invalid optimizer config");
    }

    static State initial(std::size_t n, const Config& c) {
        validate(n, c);
        return {c, 0, Vector(n), Vector(n)};
    }

    static State checked(const State& s) {
        const auto n = s.m.size();
        validate(n, s.config);
        if (s.v.size() != n) throw std::length_error("moment length mismatch");
        if (s.steps > max_steps) throw std::overflow_error("step limit");
        const auto method = s.config.method;
        const bool first = s.steps && (method == Method::momentum || method >= Method::adam);
        const bool second = s.steps && method >= Method::adagrad;
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(s.m[i]) || !std::isfinite(s.v[i]) || s.v[i] < 0 ||
                (!first && s.m[i] != 0) || (!second && s.v[i] != 0))
                throw std::invalid_argument("invalid optimizer moments");
        }
        return s;
    }

public:
    explicit Optimizer(std::size_t n, Config config = {}) : s_(initial(n, config)) {}
    explicit Optimizer(const State& snapshot) : s_(checked(snapshot)) {}
    Optimizer(const Optimizer&) = default;
    Optimizer(Optimizer&&) noexcept = default;
    Optimizer& operator=(Optimizer other) noexcept {
        std::swap(s_, other.s_);
        return *this;
    }

    std::uint64_t steps() const noexcept { return s_.steps; }
    State state() const { return s_; }

    Vector step(const Vector& params, const Vector& gradients) {
        const auto n = s_.m.size();
        if (!n || n != s_.v.size() || n != params.size() || n != gradients.size())
            throw std::length_error("wrong vector length");
        if (s_.steps >= max_steps) throw std::overflow_error("step limit");
        const Config& c = s_.config;
        const auto t = s_.steps + 1;
        double scale = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(params[i]) || !std::isfinite(gradients[i]))
                throw std::invalid_argument("nonfinite input");
            scale = std::max(scale, std::abs(gradients[i]));
        }
        double root = 1;
        if (c.clip > 0 && scale > 0) {
            double ss = 0;
            for (double g : gradients) {
                const double y = g / scale;
                ss += y * y;
            }
            root = std::sqrt(ss);
        }
        const bool clipped = c.clip > 0 && scale > c.clip / root;
        const bool adam = c.method == Method::adam || c.method == Method::adamw;
        const double corr1 = adam ? 1 - std::pow(c.beta1, static_cast<double>(t)) : 1;
        const double corr2 = adam ? 1 - std::pow(c.beta2, static_cast<double>(t)) : 1;
        const double shrink = 1 - c.lr * c.decay;
        Vector out(n);
        State next = s_;
        next.steps = t;
        for (std::size_t i = 0; i < n; ++i) {
            const double x = clipped ? (gradients[i] / scale / root) * c.clip : gradients[i];
            double direction = x;
            if (c.method == Method::momentum) {
                next.m[i] = c.beta1 * next.m[i] + x;
                direction = next.m[i];
            } else if (c.method >= Method::adagrad) {
                const double square = x * x;
                if (c.method == Method::adagrad) next.v[i] += square;
                else next.v[i] = c.beta2 * next.v[i] + (1 - c.beta2) * square;
                if (adam) next.m[i] = c.beta1 * next.m[i] + (1 - c.beta1) * x;
                const double first = adam ? next.m[i] / corr1 : x;
                const double denom = std::sqrt(next.v[i] / corr2) + c.eps;
                if (!std::isfinite(denom)) throw std::overflow_error("second moment overflow");
                direction = first / denom;
            }
            out[i] = shrink * params[i] - c.lr * direction;
            if (!std::isfinite(out[i])) throw std::overflow_error("update overflow");
        }
        s_ = std::move(next);
        return out;
    }
};

} // namespace optimize
#endif
