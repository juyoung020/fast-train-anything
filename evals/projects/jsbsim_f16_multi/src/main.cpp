// f16_multi: N JSBSim 1.3.0 F-16s, random stick policy, deterministic per --seed.
//   f16_multi --seed 0 --n-aircraft 4 --steps 400 [--root <jsbsim dir>]
#include <cstdio>
#include <cstdlib>
#include <string>
#include "fleet.h"

int main(int argc, char** argv) {
    unsigned seed = 0;
    int steps = 400;
    std::string root = JSBSIM_ROOT;
    Fleet fl;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--seed") seed = (unsigned)atoi(argv[i + 1]);
        else if (a == "--steps") steps = atoi(argv[i + 1]);
        else if (a == "--n-aircraft") fl.n = atoi(argv[i + 1]);
        else if (a == "--root") root = argv[i + 1];
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    fl.setup(root, seed);
    for (int s = 0; s < steps; s++) fl.step();
    double a = 0;
    for (double h : fl.alt_ft) a += h;
    printf("seed %u steps %d n %d mean_alt_ft %.3f\n", seed, steps, fl.n, a / fl.n);
    return 0;
}
