// A fleet of JSBSim F-16s flown by a seeded random stick/throttle policy (multi-aircraft reference).
#pragma once
#include <random>
#include <vector>
#include <string>

namespace JSBSim { class FGFDMExec; }

struct Fleet {
    int n = 4;                 // aircraft
    int frames = 6;            // 120 Hz physics frames per decision step (20 Hz)
    std::vector<JSBSim::FGFDMExec*> fdm;
    std::vector<double> cmd;   // [n, 4] aileron, elevator, rudder, throttle
    std::vector<double> alt_ft, vc_kts;  // observation per aircraft
    std::mt19937 rng;
    void setup(const std::string& root, unsigned seed);
    void decide();             // new commands from the policy (random walk)
    void step();               // one decision step: commands applied, `frames` frames of every aircraft
    ~Fleet();
};
