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
     'findings': findings, 'sol_table': [], 'gpu_other_processes': [],
     'kernels_all': [{'name': 'sim_step_kernel(float*)', 'calls': 100, 'total_us': 0.6 * us * 100}, {'name': 'observe_kernel(float*)', 'calls': 100, 'total_us': 0.05 * us * 100}]}
if mode == 'deep':
    s['deep'] = {'sim_step': deep}
json.dump(s, open(os.path.join(out, 'summary.json'), 'w'))
print(json.dumps({'verdict': 'pass'}))
