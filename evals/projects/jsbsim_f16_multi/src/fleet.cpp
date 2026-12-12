#include "fleet.h"
#include <FGFDMExec.h>
#include <initialization/FGInitialCondition.h>
#include <algorithm>
#include <cstdio>

void Fleet::setup(const std::string& root, unsigned seed) {
    rng.seed(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    cmd.assign(n * 4, 0.0);
    alt_ft.assign(n, 0.0);
    vc_kts.assign(n, 0.0);
    for (int i = 0; i < n; i++) {
        auto* f = new JSBSim::FGFDMExec();
        f->SetRootDir(SGPath(root));
        f->SetAircraftPath(SGPath("aircraft"));
        f->SetEnginePath(SGPath("engine"));
        f->SetSystemsPath(SGPath("systems"));
        f->SetDebugLevel(0);
        if (!f->LoadModel("f16")) { fprintf(stderr, "cannot load f16 from %s\n", root.c_str()); exit(1); }
        auto ic = f->GetIC();
        ic->SetAltitudeASLFtIC(8000.0 + 4000.0 * u(rng));
        ic->SetVcalibratedKtsIC(300.0 + 100.0 * u(rng));
        ic->SetPsiDegIC(360.0 * u(rng));
        ic->SetLatitudeDegIC(47.0);
        ic->SetLongitudeDegIC(122.0 + 0.1 * i);
        f->RunIC();
        f->SetPropertyValue("propulsion/set-running", -1);
        f->SetPropertyValue("fcs/throttle-cmd-norm", 0.8);
        fdm.push_back(f);
    }
}

void Fleet::decide() {
    std::normal_distribution<double> g(0.0, 0.05);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 4; j++) {
            double& c = cmd[i * 4 + j];
            c = 0.9 * c + g(rng);
            c = j == 3 ? std::clamp(c + 0.08, 0.3, 1.0) : std::clamp(c, -1.0, 1.0);
        }
}

void Fleet::step() {
    decide();
    for (int i = 0; i < n; i++) {
        auto* f = fdm[i];
        f->SetPropertyValue("fcs/aileron-cmd-norm", cmd[i * 4 + 0]);
        f->SetPropertyValue("fcs/elevator-cmd-norm", cmd[i * 4 + 1]);
        f->SetPropertyValue("fcs/rudder-cmd-norm", cmd[i * 4 + 2]);
        f->SetPropertyValue("fcs/throttle-cmd-norm", cmd[i * 4 + 3]);
        for (int k = 0; k < frames; k++) f->Run();
        alt_ft[i] = f->GetPropertyValue("position/h-sl-ft");
        vc_kts[i] = f->GetPropertyValue("velocities/vc-kts");
    }
}

Fleet::~Fleet() {
    for (auto* f : fdm) delete f;
}
