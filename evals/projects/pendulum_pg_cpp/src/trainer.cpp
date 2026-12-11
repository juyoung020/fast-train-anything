#include "pg.h"

void Trainer::setup(unsigned seed) {
    rng.seed(seed);
    env.init(n_env);
    pi.init(rng);
    env.reset_done(rng);
    ep_ret.assign(n_env, 0.0);
}

void Trainer::train_iteration() {
    int n = n_env;
    buf_obs.resize((size_t)t_len * n * 3); buf_act.resize((size_t)t_len * n);
    buf_rew.resize((size_t)t_len * n); buf_done.resize((size_t)t_len * n);
    double sum = 0; int cnt = 0;
    for (int t = 0; t < t_len; t++) {
        env.observe(obs);
        pi.mean(obs, mu);
        sample_action(mu, pi.log_std, rng, act);
        env.step(act);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < 3; j++) buf_obs[((size_t)t * n + i) * 3 + j] = obs[3 * i + j];
            buf_act[(size_t)t * n + i] = act[i];
            buf_rew[(size_t)t * n + i] = env.reward[i];
            buf_done[(size_t)t * n + i] = env.done[i];
            ep_ret[i] += env.reward[i];
            if (env.done[i]) { sum += ep_ret[i]; cnt++; ep_ret[i] = 0; episodes++; }
        }
        env.reset_done(rng);
    }
    if (cnt) last_mean_return = sum / cnt;
    pg_update(pi, buf_obs, buf_act, buf_rew, buf_done, t_len, n, gamma, lr);
}
