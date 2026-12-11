// pendulum_pg: ./pendulum_pg --seed 0 --iters 400 [--n-env 16 --t-len 64 --lr 1e-3 --log-csv f]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "pg.h"

int main(int argc, char** argv) {
    unsigned seed = 0;
    int iters = 400;
    Trainer tr;
    const char* csv = nullptr;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--seed") seed = (unsigned)atoi(argv[i + 1]);
        else if (a == "--iters") iters = atoi(argv[i + 1]);
        else if (a == "--n-env") tr.n_env = atoi(argv[i + 1]);
        else if (a == "--t-len") tr.t_len = atoi(argv[i + 1]);
        else if (a == "--lr") tr.lr = atof(argv[i + 1]);
        else if (a == "--log-csv") csv = argv[i + 1];
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    tr.setup(seed);
    FILE* f = csv ? fopen(csv, "w") : nullptr;
    if (f) fprintf(f, "iteration,env_steps,mean_return,episodes\n");
    for (int it = 0; it < iters; it++) {
        tr.train_iteration();
        if (f && (it + 1) % 10 == 0) fprintf(f, "%d,%lld,%.4f,%d\n", it + 1, (long long)(it + 1) * tr.n_env * tr.t_len, tr.last_mean_return, tr.episodes);
    }
    if (f) fclose(f);
    printf("seed %u iters %d mean_return %.2f episodes %d\n", seed, iters, tr.last_mean_return, tr.episodes);
    return 0;
}
