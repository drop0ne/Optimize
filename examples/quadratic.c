#include "optimize.h"
#include <stdio.h>

int main(void) {
    opt_state *s = NULL;
    opt_config cfg = opt_defaults();
    cfg.method = OPT_MOMENTUM;
    cfg.lr = 0.2;
    cfg.beta1 = 0.5;
    if (opt_create(&s, 2, cfg) != OPT_OK) return 1;
    double p[] = {4.0, -2.0};
    for (int k = 0; k < 60; ++k) {
        const double g[] = {p[0] - 1.0, p[1] + 1.0};
        if (opt_step(s, 2, p, g, p) != OPT_OK) {
            opt_destroy(s);
            return 1;
        }
    }
    opt_destroy(s);
    printf("C 60 [%.17g, %.17g]\n", p[0], p[1]);
    return fabs(p[0] - 1.0) < 1e-7 && fabs(p[1] + 1.0) < 1e-7 ? 0 : 1;
}
