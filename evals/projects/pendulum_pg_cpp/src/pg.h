// Batched pendulum swing-up trained with REINFORCE (linear Gaussian policy on [cos, sin, thdot]).
// Plain C++17, CPU, deterministic per --seed (std::mt19937). Reference for the C++ recorder eval.
#pragma once
#include <random>
#include <vector>

struct PendulumBatch {
    int n = 0, max_t = 200;
    double g = 10.0, m = 1.0, l = 1.0, dt = 0.05, max_torque = 2.0, max_speed = 8.0;
    std::vector<double> th, thdot;  // sim state [n]
    std::vector<int> t;             // steps into the episode [n]
    std::vector<double> reward;     // last step [n]
    std::vector<unsigned char> done;
    void init(int n_env);
    void observe(std::vector<double>& obs) const;      // obs [n, 3]
    void step(const std::vector<double>& act);         // act [n] torque
    void reset_done(std::mt19937& rng);
};

struct LinearPolicy {
    int obs_dim = 3;
    std::vector<double> w;  // [obs_dim + 1] (bias last)
    double log_std = 0.0;
    void init(std::mt19937& rng);
    void mean(const std::vector<double>& obs, std::vector<double>& mu) const;
};

void sample_action(const std::vector<double>& mu, double log_std, std::mt19937& rng, std::vector<double>& act);

struct Trainer {
    int n_env = 16, t_len = 64;
    double lr = 1e-3, gamma = 0.99;
    PendulumBatch env;
    LinearPolicy pi;
    std::mt19937 rng;
    std::vector<double> obs, mu, act;
    std::vector<double> buf_obs, buf_act, buf_rew, buf_done;  // [t_len, n, ...]
    std::vector<double> ep_ret;
    double last_mean_return = 0.0;
    int episodes = 0;
    void setup(unsigned seed);
    void train_iteration();  // one rollout of t_len steps + one policy-gradient update
};

void pg_update(LinearPolicy& pi, const std::vector<double>& obs, const std::vector<double>& act,
               const std::vector<double>& rew, const std::vector<double>& done, int t_len, int n, double gamma, double lr);
