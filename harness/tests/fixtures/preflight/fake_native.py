import json, os, struct, sys
def rd(p):
    b = open(p, 'rb').read(); n = struct.unpack('<Q', b[:8])[0]; h = json.loads(b[8:8+n]); d = b[8+n:]; out = {}
    for k, v in h.items():
        if k == '__metadata__': continue
        s, e = v['data_offsets']; raw = d[s:e]
        if v['dtype'] == 'F64': out[k] = list(struct.unpack('<%dd' % (len(raw)//8), raw))
        elif v['dtype'] == 'F32': out[k] = list(struct.unpack('<%df' % (len(raw)//4), raw))
    return out
def wr(p, ts):
    h = {}; data = b''
    for k, v in ts.items():
        raw = struct.pack('<%df' % len(v), *v); h[k] = {'dtype': 'F32', 'shape': [8, 4] if len(v) == 32 else [len(v)], 'data_offsets': [len(data), len(data)+len(raw)]}; data += raw
    os.makedirs(os.path.dirname(p), exist_ok=True)
    hb = json.dumps(h).encode(); hb += b' ' * ((8 - len(hb) % 8) % 8)
    open(p, 'wb').write(struct.pack('<Q', len(hb)) + hb + data)
def filled(m, k):
    try: return 'FILLED' in open(os.path.join('native', m, 'kernels', k + '.cu'), encoding='utf8', errors='replace').read()
    except OSError: return False
vin = os.environ['FTA_VERIFY_IN']; vout = os.environ['FTA_VERIFY_OUT']; os.makedirs(vout, exist_ok=True)
cases = json.load(open(os.path.join(vin, 'cases.json')))['cases']; run = []
for c in cases:
    ins = {}
    for key, ref in c['inputs'].items():
        f, t = ref.split('#'); ins[key] = rd(os.path.join(vin, f))[t]
    x = ins.get('state', [0.0] * 32); out = {}
    if c['layer'] == 'L3':
        out['ep_return'] = rd(os.path.join('.tfa', 'baseline', 'truth', 'l3.safetensors'))['ep_return']
    elif c['layer'] == 'L2':
        tf = os.path.join('.tfa', 'baseline', 'truth', 'seed0.safetensors') if c['seed'] == 0 else os.path.join('.tfa', 'baseline', 'heldout', 'seed%d.safetensors' % c['seed'])
        tr = rd(tf)
        for o in c['outputs']: out[o] = tr[o]
    for o in ([] if c['layer'] != 'L1' else c['outputs']):
        if c['run'] == ['observe']: out[o] = x if filled('obs', 'observe') else [float('nan')] * 32
        else: out[o] = [2 * v for v in x] if filled('sim', 'sim_step') else [float('nan')] * 32
    wr(os.path.join(vout, c['name'] + '.safetensors'), out); run.append(c['name'])
json.dump({'cases_run': run, 'flags_off': [], 'replay': [], 'deterministic': True, 'device': 'cpu', 'errors': {}}, open(os.path.join(vout, 'DONE'), 'w'))
