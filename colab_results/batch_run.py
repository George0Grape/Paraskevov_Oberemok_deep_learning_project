import subprocess, sys, itertools
for width, layers, seed in itertools.product((64, 256), (1, 4, 8), (1, 2, 3)):
    cmd = [sys.executable, '-m', 'scripts.c1_experiment', '--width', str(width), '--layers', str(layers), '--seed', str(seed), '--steps', '2000', '--eval-every', '200', '--eval-batches', '30', '--batch-size', '8', '--seq-len', '128', '--train-stories', '50000', '--val-stories', '2000', '--test-stories', '2000', '--generation-prompts', '50', '--generation-tokens', '64', '--data', '/content/c1/main_data', '--output', '/content/c1/main_results']
    print('START', width, layers, seed, flush=True)
    subprocess.run(cmd, check=True)
    print('FINISHED', width, layers, seed, flush=True)
print('ALL COMPLETE', flush=True)
