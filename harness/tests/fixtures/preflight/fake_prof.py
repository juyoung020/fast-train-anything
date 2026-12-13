import json, os, re, sys
a = sys.argv
log = os.environ.get('FTA_PREFLIGHT_LOG')
if log:
    with open(log, 'a') as f:
        f.write(json.dumps({'argv': a[1:], 'cwd': os.getcwd()}) + '\n')
deep = {'stage_share_pct': 73.4, 'stall_reasons': [{'reason': 'long_scoreboard', 'pct': 61.7}], 'spill_stores_bytes': 3321, 'local_ws_bytes': 3321}
if 'disasm' in a:
    print(json.dumps({'kernels': [{'name': 'sim_step_kernel', 'spill_stores_bytes': 3321, 'local_bytes': 3321, 'registers': 255}]}))
    sys.exit(0)
def summ(d):
    p = os.path.join(d, 'summary.json')
    return json.load(open(p)) if os.path.exists(p) else {}
pos = [x for x in a[1:] if not x.startswith('--') and x not in ('diff', 'flame', 'findings', 'report')]
if 'diff' in a:
    sa, sb = summ(pos[0]), summ(pos[1])
    ka = {k['name']: k for k in sa.get('kernels_all', [])}
    kb = {k['name']: k for k in sb.get('kernels_all', [])}
    ua, ub = sa.get('steps', {}).get('median_us', 0), sb.get('steps', {}).get('median_us', 0)
    rows = []
    for n in sorted(set(ka) | set(kb)):
        a1, b1 = ka.get(n, {}), kb.get(n, {})
        pa, pb = a1.get('total_us', 0) / max(a1.get('calls', 1), 1), b1.get('total_us', 0) / max(b1.get('calls', 1), 1)
        rows.append({'name': n, 'status': 'added' if not a1 else 'removed' if not b1 else 'changed', 'calls_a': a1.get('calls', 0), 'calls_b': b1.get('calls', 0), 'us_per_step_a': pa, 'us_per_step_b': pb, 'delta_us_per_step': pb - pa})
    print(json.dumps({'verdict': 'faster' if ub < ua else 'slower', 'step_us': {'a': ua, 'b': ub}, 'gpu_idle_pct': {'a': sa.get('breakdown_pct', {}).get('gpu_idle_pct', 0), 'b': sb.get('breakdown_pct', {}).get('gpu_idle_pct', 0)}, 'kernels': rows, 'findings_fixed': [], 'findings_new': []}))
    sys.exit(0)
if 'flame' in a:
    svg = os.path.join(pos[0], 'flame-gpu.svg')
    open(svg, 'w').write('<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg" width="200" height="20"><rect width="200" height="20" fill="#e85"/><text y="14">sim_step_kernel</text></svg>')
    print(json.dumps({'verdict': 'info', 'unit': 'us', 'total': 100, 'svg': os.path.abspath(svg), 'top_paths': [{'stack': 'step;sim_step_kernel', 'weight': 60, 'pct': 60.0}], 'tree': 'step'}))
    sys.exit(0)
if 'findings' in a:
    fs = summ(pos[0]).get('findings', [])
    print(json.dumps({'verdict': 'minor' if fs else 'clean', 'count': len(fs), 'findings': fs}))
    sys.exit(0)
if 'run' not in a:
    print(json.dumps({'verdict': 'fail', 'error': 'fake fta-prof: unsupported ' + ' '.join(a[1:])}))
    sys.exit(1)
out = a[a.index('--out') + 1]
mode = a[a.index('--mode') + 1] if '--mode' in a else 'trace'
src = open(os.path.join('native', 'sim', 'kernels', 'sim_step.cu'), encoding='utf8', errors='replace').read()
us = 100.0 if 'FAST' in src else 400.0 if 'SLOW' in src else 200.0
m = re.search(r'[\\/]r(\d+)[\\/]prof', out)
n = int(m.group(1)) + 1 if m else 0
fp = os.path.join('.tfa_test', 'findings_%d.json' % n)
findings = json.load(open(fp)) if os.path.exists(fp) else []
os.makedirs(out, exist_ok=True)
s = {'steps': {'median_us': us, 'per_s': 1e6 / us, 'measured': 100}, 'measurement': {'confidence': 'ok', 'stop': 'steady'},
     'findings': findings, 'sol_table': [], 'gpu_other_processes': [], 'breakdown_pct': {'gpu_idle_pct': 35.0},
     'kernels_all': [{'name': 'sim_step_kernel(float*)', 'calls': 100, 'total_us': 0.6 * us * 100}, {'name': 'observe_kernel(float*)', 'calls': 100, 'total_us': 0.05 * us * 100}]}
if mode == 'deep':
    s['deep'] = {'sim_step': deep}
json.dump(s, open(os.path.join(out, 'summary.json'), 'w'))
print(json.dumps({'verdict': 'pass'}))
