"""
helmholtz_pinn.py -- a small physics-informed neural network (PINN) for the 2D Helmholtz equation,
trained with Adam and with SOAP (soap_tf.py) under identical settings.

Problem (the Helmholtz benchmark of Wang, Teng & Perdikaris, SIAM J. Sci. Comput. 43, 2021):
    u_xx + u_yy + k^2 u = f(x, y)   on [-1, 1]^2,     u = 0 on the boundary,
    exact solution u = sin(a1 pi x) sin(a2 pi y),  f = (k^2 - (a1 pi)^2 - (a2 pi)^2) u.
Default a1 = 1, a2 = 2, k = 1, where both optimizers converge. The benchmark's original a2 = 4
(--a2 4) is harder: there Adam stays near the trivial solution u = 0 for more than 5000 steps.

Loss = mean(PDE residual^2) / s^2 + mean(boundary value^2), with s = (a1^2 + a2^2) pi^2 the scale
of the Laplacian, so both terms start at a comparable size.

The script shows the intended use of soap_tf.SOAP:
    - the training step (loss, second derivatives, apply_gradients) is one XLA-compiled function;
    - optimizer.after_step() is called after every step, OUTSIDE the compiled function.

Run (CPU or GPU):
    python examples/helmholtz_pinn.py                    # a2 = 2, seed 0, 5000 steps per optimizer
    python examples/helmholtz_pinn.py --seeds 0,1,2      # the README figure (median and range of 3 seeds)
    python examples/helmholtz_pinn.py --a2 4 --steps 20000

Output: the training history and the number of steps each optimizer needs to reach a relative L2
error of 1e-2, printed to the terminal; the histories as JSON (examples/helmholtz_pinn_adam_vs_soap.json)
and the convergence figure next to it. The figure is drawn by plot_convergence.py, which can also
rebuild it later from the JSON alone:  python examples/plot_convergence.py <file>.json
TF32 matrix multiplications (default on Ampere/Ada GPUs such as the L40S) are switched off unless
--tf32 is given, so that GPU and CPU runs reach the same float32 accuracy.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from soap_tf import SOAP  # noqa: E402
from plot_convergence import plot  # noqa: E402   (examples/plot_convergence.py)

class Helmholtz:
    """u_xx + u_yy + k^2 u = f on [-1, 1]^2 with exact solution sin(a1 pi x) sin(a2 pi y)."""

    def __init__(self, a1=1.0, a2=2.0, k=1.0):
        self.a1, self.a2, self.k = a1, a2, k
        self.res_scale = (a1 ** 2 + a2 ** 2) * np.pi ** 2      # scale of the Laplacian of u

    def exact(self, x, y):
        return tf.sin(self.a1 * np.pi * x) * tf.sin(self.a2 * np.pi * y)

    def forcing(self, x, y):
        return (self.k ** 2 - (self.a1 * np.pi) ** 2 - (self.a2 * np.pi) ** 2) * self.exact(x, y)


def make_model(width, depth, seed):
    """Plain tanh MLP (x, y) -> u. All kernels are 2D matrices, so SOAP preconditions every layer."""
    layers = [tf.keras.Input(shape=(2,))]
    for i in range(depth):
        init = tf.keras.initializers.GlorotNormal(seed=seed * 100 + i)
        layers.append(tf.keras.layers.Dense(width, activation='tanh', kernel_initializer=init))
    layers.append(tf.keras.layers.Dense(1, kernel_initializer=tf.keras.initializers.GlorotNormal(seed=seed * 100 + depth)))
    return tf.keras.Sequential(layers)


def pinn_losses(model, pde, xr, xb):
    """PDE residual loss on interior points xr and boundary loss on boundary points xb."""
    x, y = xr[:, 0:1], xr[:, 1:2]
    with tf.GradientTape(persistent=True) as t2:
        t2.watch([x, y])
        with tf.GradientTape(persistent=True) as t1:
            t1.watch([x, y])
            u = model(tf.concat([x, y], axis=1))
        ux, uy = t1.gradient(u, x), t1.gradient(u, y)
    uxx, uyy = t2.gradient(ux, x), t2.gradient(uy, y)
    residual = (uxx + uyy + pde.k ** 2 * u - pde.forcing(x, y)) / pde.res_scale
    loss_r = tf.reduce_mean(tf.square(residual))
    loss_b = tf.reduce_mean(tf.square(model(xb)))          # exact solution is 0 on the boundary
    return loss_r, loss_b


def make_train_step(model, optimizer, pde):
    """One XLA-compiled training step. It works with SOAP and with any Keras optimizer."""
    @tf.function(jit_compile=True)
    def train_step(xr, xb):
        with tf.GradientTape() as tape:
            loss_r, loss_b = pinn_losses(model, pde, xr, xb)
            loss = loss_r + loss_b
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss, loss_r, loss_b
    return train_step


def sample_points(rng, n_res, n_bc):
    """Uniform random interior points and points on the four edges, resampled every step."""
    xr = rng.uniform((n_res, 2), -1.0, 1.0)
    t = rng.uniform((n_bc, 1), -1.0, 1.0)
    side = tf.ones((n_bc // 4, 1))
    tt = tf.split(t, 4)
    xb = tf.concat([tf.concat([-side, tt[0]], 1), tf.concat([side, tt[1]], 1),
                    tf.concat([tt[2], -side], 1), tf.concat([tt[3], side], 1)], axis=0)
    return xr, xb


def relative_l2(model, grid):
    xy, u_true = grid
    u_pred = model(xy)
    return float(tf.norm(u_pred - u_true) / tf.norm(u_true))


def train(name, args, pde, grid, seed):
    tf.keras.utils.set_random_seed(seed)
    model = make_model(args.width, args.depth, seed)            # same initial weights for both optimizers
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        args.lr, decay_steps=args.steps, alpha=args.lr_final / args.lr)
    if name == 'soap':
        optimizer = SOAP(learning_rate=schedule)
    else:
        optimizer = tf.keras.optimizers.Adam(learning_rate=schedule)
    optimizer.build(model.trainable_variables)
    train_step = make_train_step(model, optimizer, pde)
    rng = tf.random.Generator.from_seed(seed + 1)               # same collocation points for both optimizers

    hist = {'step': [], 'loss': [], 'error': []}
    t0 = time.time()
    for it in range(1, args.steps + 1):
        xr, xb = sample_points(rng, args.n_res, args.n_bc)
        loss, loss_r, loss_b = train_step(xr, xb)
        if name == 'soap':
            optimizer.after_step()                              # eigenbasis updates, outside XLA
        if it == 1:
            t1 = time.time()                                    # after compilation
        do_eval = (it % args.eval_every == 0) or it == 1 or it == args.steps
        do_print = (it % args.print_every == 0) or it == 1 or it == args.steps
        if do_eval or do_print:
            err = relative_l2(model, grid)
        if do_eval:
            hist['step'].append(it); hist['loss'].append(float(loss)); hist['error'].append(err)
        if do_print:
            print(f'{name:5s} seed {seed} step {it:6d}  loss {float(loss):.3e}  (pde {float(loss_r):.2e}, '
                  f'bc {float(loss_b):.2e})  rel. L2 error {err:.3e}  {time.time() - t0:6.1f} s', flush=True)
    hist['time'] = time.time() - t0
    hist['ms_per_step'] = 1e3 * (time.time() - t1) / max(args.steps - 1, 1)   # includes the error evaluations
    hist['steps_to_target'] = next((s for s, e in zip(hist['step'], hist['error']) if e <= args.target), None)
    return hist


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--a1', type=float, default=1.0, help='x frequency of the exact solution (in units of pi)')
p.add_argument('--a2', type=float, default=2.0, help='y frequency of the exact solution (benchmark: 4)')
p.add_argument('--k', type=float, default=1.0, help='wavenumber')
p.add_argument('--steps', type=int, default=5000)
p.add_argument('--lr', type=float, default=3e-3, help='initial learning rate (both optimizers)')
p.add_argument('--lr-final', type=float, default=3e-5, help='final learning rate of the cosine decay')
p.add_argument('--width', type=int, default=64)
p.add_argument('--depth', type=int, default=4, help='number of hidden layers')
p.add_argument('--n-res', type=int, default=2048, help='interior collocation points per step')
p.add_argument('--n-bc', type=int, default=512, help='boundary points per step (multiple of 4)')
p.add_argument('--optimizers', default='adam,soap')
p.add_argument('--seeds', default='0', help='comma-separated seeds, e.g. 0,1,2')
p.add_argument('--eval-every', type=int, default=50, help='steps between error evaluations')
p.add_argument('--print-every', type=int, default=500)
p.add_argument('--target', type=float, default=1e-2, help='error level for the steps-to-target count')
p.add_argument('--tf32', action='store_true', help='allow TF32 matrix multiplications on GPUs')
p.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             'helmholtz_pinn_adam_vs_soap.png'))
args = p.parse_args()
tf.config.experimental.enable_tensor_float_32_execution(args.tf32)
gpus = tf.config.list_physical_devices('GPU')
print(f'TensorFlow {tf.__version__}, device: {gpus[0].name if gpus else "CPU"}, TF32 {"on" if args.tf32 else "off"}')
pde = Helmholtz(args.a1, args.a2, args.k)

n = 201
g = tf.linspace(-1.0, 1.0, n)
X, Y = tf.meshgrid(g, g)
xy = tf.stack([tf.reshape(X, [-1]), tf.reshape(Y, [-1])], axis=1)
grid = (xy, pde.exact(xy[:, 0:1], xy[:, 1:2]))

seeds = [int(q) for q in args.seeds.split(',')]
runs = {name.strip(): [] for name in args.optimizers.split(',')}
for seed in seeds:
    for name in runs:
        runs[name].append(train(name, args, pde, grid, seed))

print(f'\nsummary (a1 = {args.a1:g}, a2 = {args.a2:g}, k = {args.k:g}, {args.steps} steps)')
for name, hists in runs.items():
    for seed, h in zip(seeds, hists):
        print(f"  {name:5s} seed {seed}  final loss {h['loss'][-1]:.3e}  final rel. L2 error {h['error'][-1]:.3e}  "
              f"steps to error {args.target:g}: {h['steps_to_target']}  "
              f"{h['ms_per_step']:.1f} ms per step")
with open(os.path.splitext(args.out)[0] + '.json', 'w') as f:
    json.dump({'args': vars(args), 'seeds': seeds, 'device': gpus[0].name if gpus else 'CPU',
               'tensorflow': tf.__version__, 'runs': runs}, f)
plot(runs, vars(args), args.out)
