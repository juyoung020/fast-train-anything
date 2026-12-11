#include <cmath>
#include "pg.h"
static const double PI = 3.14159265358979323846;

static double angle_normalize(double x) { return std::fmod(x + PI, 2 * PI) - PI + (std::fmod(x + PI, 2 * PI) < 0 ? 2 * PI : 0); }

void PendulumBatch::init(int n_env) {
    n = n_env;
    th.assign(n, 0.0); thdot.assign(n, 0.0); t.assign(n, 0); reward.assign(n, 0.0); done.assign(n, 1);
}

void PendulumBatch::observe(std::vector<double>& obs) const {
    obs.resize(3 * n);
    for (int i = 0; i < n; i++) {
        obs[3 * i] = std::cos(th[i]);
        obs[3 * i + 1] = std::sin(th[i]);
        obs[3 * i + 2] = thdot[i];
    }
}

void PendulumBatch::step(const std::vector<double>& act) {
    for (int i = 0; i < n; i++) {
        double u = std::fmax(-max_torque, std::fmin(max_torque, act[i]));
        double a = angle_normalize(th[i]);
        reward[i] = -(a * a + 0.1 * thdot[i] * thdot[i] + 0.001 * u * u);
        double nd = thdot[i] + (3 * g / (2 * l) * std::sin(th[i]) + 3.0 / (m * l * l) * u) * dt;
        nd = std::fmax(-max_speed, std::fmin(max_speed, nd));
        th[i] += nd * dt;
        thdot[i] = nd;
        t[i] += 1;
        done[i] = t[i] >= max_t;
    }
}

void PendulumBatch::reset_done(std::mt19937& rng) {
    std::uniform_real_distribution<double> uth(-PI, PI), uv(-1.0, 1.0);
    for (int i = 0; i < n; i++) {
        if (!done[i]) continue;
        th[i] = uth(rng);
        thdot[i] = uv(rng);
        t[i] = 0;
        done[i] = 0;
    }
}
