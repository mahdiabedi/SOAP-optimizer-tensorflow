"""
soap_tf.py -- SOAP optimizer for TensorFlow.

Reference:
    N. Vyas et al., "SOAP: Improving and Stabilizing Shampoo using Adam",
    ICLR 2025, arXiv:2409.11321.


Standalone implementation for custom training loops. 
It runs eagerly and inside @tf.function / XLA (jit_compile=True). 
-> It is NOT a keras.optimizers.Optimizer subclass, 
model.compile() / model.fit() are not supported; it works with tf.Variable and Keras 3 variables.

Usage example:
    from soap_tf import SOAP

    optimizer = SOAP(learning_rate=lr)          # float, tf.Variable, Keras LearningRateSchedule, or callable(step)
    optimizer.build(model.trainable_variables)  # optional; otherwise built on the first apply_gradients call

    for it in range(n_steps):
        loss = train_step(model, optimizer, ...)  # calls optimizer.apply_gradients(zip(grads, vars));
                                                  # may be @tf.function(jit_compile=True)
        optimizer.after_step()                    # call after EVERY step, OUTSIDE the compiled function (important!!)

Algorithm, for a 2D weight matrix W (m x n, max(m, n) <= max_precondition_dim) with gradient G:
    L <- b_s L + (1 - b_s) G G^T,  R <- b_s R + (1 - b_s) G^T G      (Shampoo statistics; b_s = shampoo_beta)
    M <- b1 M + (1 - b1) G                                             (first moment, original basis)
    V <- b2 V + (1 - b2) (Q_L^T G Q_R)^2                                (second moment, eigenbasis)
    W <- W - lr * sqrt(1 - b2^t) / (1 - b1^t) * Q_L [ (Q_L^T M Q_R) / (sqrt(V) + eps) ] Q_R^T
    W <- W - lr * weight_decay * W                                     (decoupled weight decay, applied after the update)

Eigenbases Q_L, Q_R of L and R:
    - They start as the identity, so the first step of each matrix is a plain Adam step.
    - The after_step() call that follows a matrix's first step computes exact eigenbases with eigh
      (columns in descending eigenvalue order) and resets M, V and the step counter t, so the moments
      and the bias correction restart in the new basis.
    - After that, every precondition_frequency steps, each basis is refreshed with one QR
      power-iteration step. Its columns are first sorted by descending estimated eigenvalue and the
      rows/columns of V are permuted to match. M is stored in the original basis and needs no
      permutation; V is not rotated into the refreshed basis (as in the official implementation).

Fallback to AdamW (same hyperparameters, same update without rotation):
    vectors (e.g. biases), tensors of rank other than 2 (e.g. convolution kernels), and matrices with
    a dimension larger than max_precondition_dim. One step counter t is tracked per variable.

Why after_step()?
    The per-step update (apply_gradients) consists only of cheap matrix multiplications and runs
    cleanly inside an XLA-compiled training step. The eigenbasis updates (eigh / QR) run outside XLA
    in after_step(), as regular GPU/CPU kernels and only when due. Keeping eigh/QR inside
    jit_compile slowed the training of a 256-wide network from 0.074 s to 1.9 s per step on an L40S GPU.
    -> If after_step() is never called, the eigenbases stay the identity and the optimizer is Adam with
    beta1 = beta2 = 0.95 that still pays for computing L and R, which is not a valid SOAP test.

Arguments:
    learning_rate          float, tf.Variable, Keras LearningRateSchedule, or callable(step); a schedule or
                           callable is evaluated at self.iterations (number of apply_gradients calls).
    beta1, beta2           first- and second-moment decay rates (default 0.95, 0.95, as in the paper).
    epsilon                added to sqrt(V) (default 1e-8).
    weight_decay           decoupled weight decay (default 0.0).
    shampoo_beta           decay rate of L and R; None or a negative value means beta2 (default None).
    precondition_frequency steps between QR refreshes of the eigenbases (default 10).
    max_precondition_dim   largest matrix dimension that is preconditioned (default 10000); an m x n
                           matrix also stores L and Q_L (m x m) and R and Q_R (n x n).

Attributes:
    lr_scale               dict {id(variable): factor}: optional learning-rate multiplier per variable
                           (default 1.0), e.g. optimizer.lr_scale[id(layer.kernel)] = 0.1.
                           Set it before the training step is traced; it is read as a Python constant.
    iterations             tf.Variable counting apply_gradients calls.

Notes:
    - Supports float32 and float64 variables.
    - Eager and XLA runs can diverge slightly after step 2: after one step the Shampoo statistics of
      thin layers are rank-deficient, so the exact null-space eigenvectors depend on floating-point
      round-off. Final convergence is unaffected.

M.M. Abedi, Dec 2026
"""
import tensorflow as tf


class SOAP:
    """SOAP optimizer for custom TensorFlow training loops"""

    def __init__(self, learning_rate=3e-3, beta1=0.95, beta2=0.95, epsilon=1e-8, weight_decay=0.0, shampoo_beta=None,
                 precondition_frequency=10, max_precondition_dim=10000, name='soap_tf'):
        self.learning_rate = learning_rate          # float, tf.Variable, Keras LearningRateSchedule, or callable(step)
        self.b1, self.b2, self.eps, self.wd = float(beta1), float(beta2), float(epsilon), float(weight_decay)
        self.bs = self.b2 if shampoo_beta is None or shampoo_beta < 0 else float(shampoo_beta)
        self.freq, self.maxd = int(precondition_frequency), int(max_precondition_dim)
        self.iterations = tf.Variable(0, dtype=tf.int64, trainable=False, name=name + '_iterations')
        self.slots = {}; self.lr_scale = {}; self._new = []; self._refresh_qr = None; self._k = 0

    # ------------------------------------------------------------------ state
    @staticmethod
    def _key(v):
        return id(v)

    def build(self, var_list):
        """Allocate optimizer state for var_list (also invoked automatically on the first apply_gradients call)."""
        for v in var_list:
            if self._key(v) in self.slots:
                continue
            dt = tf.as_dtype(v.dtype); shp = tuple(int(q) for q in v.shape)
            z = lambda sh: tf.Variable(tf.zeros(sh, dt), trainable=False)
            s = dict(var=v, m=z(shp), V=z(shp), t=tf.Variable(0.0, dtype=dt, trainable=False), mat=False)
            if len(shp) == 2 and max(shp) <= self.maxd:
                m_, n_ = shp
                s.update(mat=True, GL=z((m_, m_)), GR=z((n_, n_)), QL=tf.Variable(tf.eye(m_, dtype=dt), trainable=False),
                         QR=tf.Variable(tf.eye(n_, dtype=dt), trainable=False))
            self.slots[self._key(v)] = s; self._new.append(self._key(v))
        self._refresh_qr = tf.function(self._qr_all)                    # retrace for the current set of matrix slots

    def _lr(self):
        lr = self.learning_rate
        return lr(self.iterations) if callable(lr) else lr

    # --------------------------------------------- per-step update (compiled)
    def apply_gradients(self, grads_and_vars):
        """Perform one SOAP step (AdamW for non-matrix variables); works eagerly and inside tf.function / jit_compile."""
        gv = [(g, v) for g, v in grads_and_vars if g is not None]
        if any(self._key(v) not in self.slots for _, v in gv):
            with tf.init_scope():
                self.build([v for _, v in gv])
        lr0 = self._lr()
        for g, v in gv:
            s = self.slots[self._key(v)]; dt = tf.as_dtype(v.dtype); s['t'].assign_add(1.0); tt = s['t']
            g = tf.cast(tf.convert_to_tensor(g), dt)
            lr = tf.cast(lr0, dt) * self.lr_scale.get(self._key(v), 1.0)
            step = lr * tf.sqrt(1.0 - self.b2 ** tt) / (1.0 - self.b1 ** tt)   # bias-corrected step size
            s['m'].assign(self.b1 * s['m'] + (1.0 - self.b1) * g)              # first moment, original basis
            if not s['mat']:                                                    # AdamW fallback
                s['V'].assign(self.b2 * s['V'] + (1.0 - self.b2) * tf.square(g))
                v.assign_sub(step * s['m'] / (tf.sqrt(s['V']) + self.eps))
            else:                                                               # SOAP: Adam in the eigenbasis
                QL, QR = s['QL'], s['QR']
                gp = tf.matmul(QL, tf.matmul(g, QR), transpose_a=True)         # Q_L^T G Q_R
                s['V'].assign(self.b2 * s['V'] + (1.0 - self.b2) * tf.square(gp))
                mp = tf.matmul(QL, tf.matmul(s['m'], QR), transpose_a=True)    # Q_L^T M Q_R
                v.assign_sub(step * tf.matmul(QL, tf.matmul(mp / (tf.sqrt(s['V']) + self.eps), QR, transpose_b=True)))
                s['GL'].assign(self.bs * s['GL'] + (1.0 - self.bs) * tf.matmul(g, g, transpose_b=True))
                s['GR'].assign(self.bs * s['GR'] + (1.0 - self.bs) * tf.matmul(g, g, transpose_a=True))
            if self.wd > 0:                                                     # decoupled weight decay, after the update
                v.assign_sub(lr * self.wd * v)
        self.iterations.assign_add(1)

    # ----------------------------------- eigenbasis updates (outside XLA step)
    def _eig_new(self):
        """Compute exact eigenbases (descending eigenvalues) for newly stepped matrices and reset their moments and t."""
        for r in self._new:
            s = self.slots[r]
            if not s['mat']:
                continue
            for G, Q in ((s['GL'], s['QL']), (s['GR'], s['QR'])):
                _, U = tf.linalg.eigh(G); Q.assign(tf.reverse(U, [1]))
            s['m'].assign(tf.zeros_like(s['m'])); s['V'].assign(tf.zeros_like(s['V'])); s['t'].assign(0.0)
        self._new = []

    def _qr_all(self):
        """Run one QR power-iteration step per eigenbasis, preserving descending eigenvalue order and permuting V."""
        for s in self.slots.values():
            if not s['mat']:
                continue
            for ax_, (G, Q) in enumerate(((s['GL'], s['QL']), (s['GR'], s['QR']))):
                est = tf.linalg.diag_part(tf.matmul(Q, tf.matmul(G, Q), transpose_a=True))   # eigenvalue estimates
                order = tf.argsort(est, direction='DESCENDING'); Qs = tf.gather(Q, order, axis=1)
                s['V'].assign(tf.gather(s['V'], order, axis=ax_))
                q_, _ = tf.linalg.qr(tf.matmul(G, Qs)); Q.assign(q_)

    def after_step(self, k=None):
        """Call after every training step, outside any XLA-compiled function. k = steps completed (tracked automatically if None)."""
        self._k = self._k + 1 if k is None else int(k)
        if self._new:
            self._eig_new()
        elif self._k % self.freq == 0 and self._refresh_qr is not None:
            self._refresh_qr()
