#pragma once
#include <random>
#include <vector>
#include <string>

namespace JSBSim { class FGFDMExec; }

struct Fleet {
    int n = 4;
    int frames = 6;
    std::vector<JSBSim::FGFDMExec*> fdm;
    std::vector<double> cmd;
    std::vector<double> alt_ft, vc_kts;
    std::mt19937 rng;
    void setup(const std::string& root, unsigned seed);
    void decide();
    void step();
    ~Fleet();
};
