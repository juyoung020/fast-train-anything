import sys
src = open('sim/kernels/sim_step.cu', encoding='utf8', errors='replace').read() if __import__('os').path.exists('sim/kernels/sim_step.cu') else ''
if 'BROKEN' in src:
    sys.stderr.write('error: failed to run custom build command for `fta-app v0.1.0`\n')
    sys.stderr.write('  --- stderr\n')
    sys.stderr.write('  sim\\kernels\\sim_step.cu(12): error: identifier "obs_buf" is undefined\n')
    sys.stderr.write('  1 error detected in the compilation of "sim\\kernels\\sim_step.cu".\n')
    sys.exit(1)
print('fake build ok')
