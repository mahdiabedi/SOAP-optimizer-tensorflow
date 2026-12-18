"""
plot_convergence.py -- convergence figure for the Helmholtz PINN example (Adam vs SOAP), made from the
JSON history that helmholtz_pinn.py writes. Rebuilds the figure without retraining, e.g. from a run on a
GPU server.

    python examples/plot_convergence.py examples/helmholtz_pinn_adam_vs_soap.json
    python examples/plot_convergence.py results.json --out figure.png

Left: training loss; right: relative L2 error, both vs. step. Lines are the median over seeds, bands the
min-max range; dots mark the median number of steps to reach the target error (default 1e-2).
"""
import argparse
import json
import os

import numpy as np


def plot(runs, settings, path):
    """runs: {optimizer: [history per seed]}, each history a dict with 'step', 'loss', 'error' and
    'steps_to_target'; settings: dict with 'a1', 'a2', 'steps' and 'target'."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {'adam': 'black', 'soap': '#d62728'}                     # Adam black, SOAP red
    labels = {'adam': 'Adam', 'soap': 'SOAP'}
    title_font = dict(family='serif', weight='bold')
    target = settings['target']
    n_seeds = len(next(iter(runs.values())))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, hists in runs.items():
        steps = np.array(hists[0]['step'])
        reached = [h['steps_to_target'] for h in hists]
        s_med = int(np.median(reached)) if all(r is not None for r in reached) else None
        label = labels.get(name, name)
        for ax, key in zip(axes, ('loss', 'error')):
            y = np.array([h[key] for h in hists])
            ax.fill_between(steps, y.min(0), y.max(0), color=colors.get(name), alpha=0.15, lw=0)
            lab = label if key == 'loss' or s_med is None else f'{label}: error {target:g} after {s_med} steps'
            ax.semilogy(steps, np.median(y, 0), color=colors.get(name), lw=2, label=lab)
        if s_med is not None:
            axes[1].plot([s_med], [target], 'o', color=colors.get(name), ms=7, zorder=5)
    axes[1].axhline(target, color='0.5', lw=0.8, ls='--')
    axes[0].set(xlabel='step', ylabel='loss')
    axes[1].set(xlabel='step', ylabel='relative L2 error')
    axes[0].set_title('Training loss', fontsize=12, **title_font)
    axes[1].set_title(f'Relative L2 error (steps to reach {target:g} marked)', fontsize=12, **title_font)
    for ax in axes:
        ax.grid(True, which='major', alpha=0.3); ax.set_xlim(0, settings['steps']); ax.legend(frameon=False)
    seeds_txt = f'median and range of {n_seeds} seeds' if n_seeds > 1 else 'one seed'
    fq = lambda a: '' if a == 1 else f'{a:g}'                         # sin(πx) instead of sin(1πx)
    fig.suptitle(f"Helmholtz PINN, u = sin({fq(settings['a1'])}\u03c0x) sin({fq(settings['a2'])}\u03c0y)\n"
                 f'Adam vs SOAP, same learning-rate schedule ({seeds_txt})', fontsize=13, **title_font)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    print('saved', path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('json', help='history file written by helmholtz_pinn.py')
    p.add_argument('--out', default=None, help='figure path (default: the JSON path with .png)')
    a = p.parse_args()
    with open(a.json) as f:
        d = json.load(f)
    plot(d['runs'], d['args'], a.out or os.path.splitext(a.json)[0] + '.png')


if __name__ == '__main__':
    main()
