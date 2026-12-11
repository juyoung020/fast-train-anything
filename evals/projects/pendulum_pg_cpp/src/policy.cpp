#include <cmath>
#include "pg.h"

void LinearPolicy::init(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 0.1);
    w.resize(obs_dim + 1);
    for (auto& x : w) x = nd(rng);
    log_std = 0.0;
}

void LinearPolicy::mean(const std::vector<double>& obs, std::vector<double>& mu) const {
    int n = (int)obs.size() / obs_dim;
    mu.resize(n);
    for (int i = 0; i < n; i++) {
        double s = w[obs_dim];
        for (int j = 0; j < obs_dim; j++) s += w[j] * obs[obs_dim * i + j];
        mu[i] = 2.0 * std::tanh(s);
    }
}

void sample_action(const std::vector<double>& mu, double log_std, std::mt19937& rng, std::vector<double>& act) {
    std::normal_distribution<double> nd(0.0, 1.0);
    act.resize(mu.size());
    double sd = std::exp(log_std);
    for (size_t i = 0; i < mu.size(); i++) act[i] = mu[i] + sd * nd(rng);
}

void pg_update(LinearPolicy& pi, const std::vector<double>& obs, const std::vector<double>& act,
               const std::vector<double>& rew, const std::vector<double>& done, int t_len, int n, double gamma, double lr) {
    std::vector<double> ret(t_len * n);
    std::vector<double> run(n, 0.0);
    for (int t = t_len - 1; t >= 0; t--)
        for (int i = 0; i < n; i++) {
            run[i] = rew[t * n + i] + gamma * run[i] * (1.0 - done[t * n + i]);
            ret[t * n + i] = run[i];
        }
    double mean = 0, var = 0;
    for (double r : ret) mean += r;
    mean /= ret.size();
    for (double r : ret) var += (r - mean) * (r - mean);
    double sdv = std::sqrt(var / ret.size()) + 1e-8;
    int d = pi.obs_dim;
    std::vector<double> gw(d + 1, 0.0);
    double gls = 0.0, sd = std::exp(pi.log_std);
    for (int k = 0; k < t_len * n; k++) {
        const double* o = &obs[d * k];
        double s = pi.w[d];
        for (int j = 0; j < d; j++) s += pi.w[j] * o[j];
        double th = std::tanh(s), mu = 2.0 * th;
        double z = (act[k] - mu) / sd;
        double adv = (ret[k] - mean) / sdv;
        double dmu = adv * z / sd * 2.0 * (1 - th * th);
        for (int j = 0; j < d; j++) gw[j] += dmu * o[j];
        gw[d] += dmu;
        gls += adv * (z * z - 1.0);
    }
    for (int j = 0; j <= d; j++) pi.w[j] += lr * gw[j] / (t_len * n);
    pi.log_std = std::fmax(-2.0, std::fmin(1.0, pi.log_std + lr * gls / (t_len * n)));
}
