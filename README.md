# SOAP optimizer for TensorFlow

An independent, unofficial TensorFlow implementation of **SOAP** (Vyas et al., *SOAP: Improving and Stabilizing Shampoo using Adam*, ICLR 2025, [arXiv:2409.11321](https://arxiv.org/abs/2409.11321)) for custom training loops. Official PyTorch implementation by the authors: [nikhilvyas/SOAP](https://github.com/nikhilvyas/SOAP).

Tested with TensorFlow 2.18 (NVIDIA L40S GPU) and TensorFlow 2.22 (CPU).

## Usage

Copy [`soap_tf.py`](soap_tf.py) into your project (no dependencies beyond TensorFlow). Works with `tf.Variable` and Keras 3 variables in `float32` or `float64`:

```python
from soap_tf import SOAP

optimizer = SOAP(learning_rate=3e-3)          # float, tf.Variable, Keras schedule, or callable(step)
optimizer.build(model.trainable_variables)    # optional

@tf.function(jit_compile=True)
def train_step(x, y):
    with tf.GradientTape() as tape:
        loss = loss_fn(model(x), y)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss

for step in range(n_steps):
    loss = train_step(x, y)
    optimizer.after_step()                    # call after EVERY step, outside the compiled function
```

- **Why `after_step()`?** `apply_gradients` uses only cheap matrix multiplications so it compiles cleanly with XLA (`jit_compile=True`), while the eigenbasis updates (`eigh` / QR) run outside XLA only when due (keeping them inside XLA slowed a 256-wide network from 0.074 s to 1.9 s per step on an L40S). Without `after_step()`, the eigenbases stay the identity and SOAP reduces to Adam with β₁ = β₂ = 0.95.
- **Scope:** Designed for custom training loops (not a `keras.optimizers.Optimizer` subclass, so not for `model.fit()`). 2D weight matrices up to `max_precondition_dim` use two-sided SOAP; biases, non-2D tensors, and larger matrices fall back to AdamW.

### Arguments

| Argument | Default | Description |
|---|---|---|
| `learning_rate` | `3e-3` | float, `tf.Variable`, Keras `LearningRateSchedule`, or `callable(step)` |
| `beta1`, `beta2` | `0.95`, `0.95` | first- and second-moment decay rates |
| `epsilon` | `1e-8` | numerical stability term added to √V |
| `weight_decay` | `0.0` | decoupled (AdamW-style) weight decay |
| `shampoo_beta` | `None` (`= beta2`) | decay rate of the Shampoo statistics `L` and `R` |
| `precondition_frequency` | `10` | steps between QR eigenbasis refreshes |
| `max_precondition_dim` | `10000` | matrices with a larger dimension fall back to AdamW |

Optional per-variable learning-rate multipliers can be set via `optimizer.lr_scale[id(var)] = factor` before tracing.

## Example: Helmholtz PINN (Adam vs. SOAP)

[`examples/helmholtz_pinn.py`](examples/helmholtz_pinn.py) compares Adam and SOAP on a physics-informed neural network (PINN) for the 2D Helmholtz equation u_xx + u_yy + k²u = f on [−1, 1]² with u = 0 on the boundary and exact solution u = sin(πx) sin(2πy), k = 1. This is a lower-frequency version of the Helmholtz benchmark of Wang, Teng & Perdikaris (2021, [arXiv:2001.04536](https://arxiv.org/abs/2001.04536)), which uses sin(4πy) (`--a2 4`). Both optimizers use the same network, initial weights, collocation points, and cosine learning-rate schedule:

```bash
pip install -r requirements.txt
python examples/helmholtz_pinn.py --seeds 0,1,2
```

![Adam vs SOAP on the Helmholtz PINN: training loss and relative L2 error vs. step](examples/helmholtz_pinn_adam_vs_soap.png)

On an NVIDIA L40S (3 seeds, 5000 steps), SOAP reaches a relative L2 error of 1e-2 after 600–800 steps, against 2100–2450 for Adam, and ends at 2–3 × 10⁻⁴ against 3–5 × 10⁻³, at a similar cost per step (6.3–6.6 ms vs 5.1–5.8 ms, measured on a GPU shared with other jobs).

The run saves its loss and error histories as JSON ([`examples/helmholtz_pinn_adam_vs_soap.json`](examples/helmholtz_pinn_adam_vs_soap.json)); the figure can be redrawn from it without retraining:

```bash
python examples/plot_convergence.py examples/helmholtz_pinn_adam_vs_soap.json
```

For larger application tests using this optimizer, see [Spectrally-Preconditioned-Helmholtz-Solver](https://github.com/mahdiabedi/Spectrally-Preconditioned-Helmholtz-Solver).

## Citation

If you use this code, please cite this repository (GitHub's "Cite this repository" button, from [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{abedi2026soaptf,
  author = {Abedi, M. M.},
  title  = {{SOAP} optimizer for {TensorFlow}},
  year   = {2026},
  url    = {https://github.com/mahdiabedi/SOAP-optimizer-tensorflow}
}
```

and the SOAP paper:

```bibtex
@inproceedings{vyas2025soap,
  title     = {{SOAP}: Improving and Stabilizing {Shampoo} using {Adam}},
  author    = {Vyas, Nikhil and Morwani, Depen and Zhao, Rosie and Kwun, Mujin and Shapira, Itai and Brandfonbrener, David and Janson, Lucas and Kakade, Sham},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025}
}
```
