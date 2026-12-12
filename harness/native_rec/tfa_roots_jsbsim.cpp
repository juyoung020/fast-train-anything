// tfa_roots_jsbsim.cpp - named-root adapter for JSBSim (record build only; added to the libJSBSim
// target by tfa_project.cmake, never to the user's own sources). An FGFDMExec's state lives behind
// pointers (models, the property tree's tied getters), so the recorder reads it by name: every
// numeric leaf of the instance's property tree, in tree order, as one f64 vector `<obj>.props`.
// Compiled without -finstrument-functions; getters it calls are ignored by the recorder (reentrancy guard).
#include <FGFDMExec.h>
#include <input_output/FGPropertyManager.h>
#include <string>

extern "C" {
typedef void (*tfa_emit_fn)(void* ctx, const char* name, double v);
typedef void (*tfa_roots_fn)(void* obj, tfa_emit_fn emit, void* ctx);
void tfa_register_roots(const char* kind, tfa_roots_fn fn);
int tfa_roots_jsbsim_anchor = 0;  // referenced with -Wl,-u so the archive member is linked
}

namespace {
__attribute__((no_instrument_function)) void walk(SGPropertyNode* n, std::string& path, tfa_emit_fn emit, void* ctx) {
    int nc = n->nChildren();
    if (nc == 0) {
        switch (n->getType()) {
            case simgear::props::BOOL: case simgear::props::INT: case simgear::props::LONG:
            case simgear::props::FLOAT: case simgear::props::DOUBLE:
                emit(ctx, path.c_str(), n->getDoubleValue());
                break;
            default: break;
        }
        return;
    }
    for (int i = 0; i < nc; i++) {
        SGPropertyNode* c = n->getChild(i);
        if (!c) continue;
        size_t L = path.size();
        if (L) path += '/';
        path += c->getDisplayName(true);
        walk(c, path, emit, ctx);
        path.resize(L);
    }
}
__attribute__((no_instrument_function)) void roots(void* obj, tfa_emit_fn emit, void* ctx) {
    auto* f = static_cast<JSBSim::FGFDMExec*>(obj);
    auto pm = f->GetPropertyManager();
    if (!pm || !pm->GetNode()) return;
    std::string path;
    walk(pm->GetNode(), path, emit, ctx);
}
struct Reg { __attribute__((no_instrument_function)) Reg() { tfa_register_roots("jsbsim", roots); } } reg;
}  // namespace
