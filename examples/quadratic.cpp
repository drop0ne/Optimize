#include "optimize.hpp"
#include <iostream>

int main() {
    optimize::Config cfg;
    cfg.method = optimize::Method::momentum;
    cfg.lr = 0.2;
    cfg.beta1 = 0.5;
    optimize::Optimizer opt(2, cfg);
    optimize::Vector p{4, -2};
    for (int i = 0; i < 60; ++i)
        p = opt.step(p, {p[0] - 1, p[1] + 1});
    std::cout.precision(17);
    std::cout << "C++ " << opt.steps() << " [" << p[0] << ", " << p[1] << "]\n";
    return std::abs(p[0] - 1) < 1e-7 && std::abs(p[1] + 1) < 1e-7 ? 0 : 1;
}
