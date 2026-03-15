import numpy as np


class VanillaRNN:
    """
    Single-layer RNN with a binary classification head.

    At each timestep t:
        h_t = tanh(W_hh @ h_{t-1} + W_xh @ x_t + b_h)

    After the final timestep, a linear layer maps h_T to a logit,
    and we apply sigmoid for binary prediction.

    Two weight matrices (W_xh, W_hh) rather than one concatenated matrix
    so the recurrent and input contributions are easy to inspect separately.
    """

    def __init__(self, input_size: int, hidden_size: int):
        self.hidden_size = hidden_size

        # W_hh initialised as a random orthogonal matrix so its spectral radius
        # is exactly 1 — this lets gradient and signal flow across many timesteps
        # without exploding or vanishing. W_xh and W_hy use small random init.
        self.W_xh = np.random.randn(hidden_size, input_size) * 0.1
        self.W_hh = _random_orthogonal(hidden_size)
        self.b_h  = np.zeros(hidden_size)

        self.W_hy = np.random.randn(1, hidden_size) * 0.1
        self.b_y  = np.zeros(1)

    def forward(self, sequence: np.ndarray):
        """
        Run the RNN over a sequence of shape (T,) or (T, input_size).
        Returns the final sigmoid probability and cached values for BPTT.
        """
        if sequence.ndim == 1:
            # treat each timestep as a scalar input
            xs = sequence.reshape(-1, 1).astype(float)
        else:
            xs = sequence.astype(float)

        T = len(xs)
        h = np.zeros(self.hidden_size)

        hs = [h]           # hs[0] = h_0 (zeros), hs[t] = h after step t
        pre_acts = []      # pre-tanh values, needed for gradient of tanh

        for t in range(T):
            pre = self.W_xh @ xs[t] + self.W_hh @ h + self.b_h
            h = np.tanh(pre)
            pre_acts.append(pre)
            hs.append(h)

        logit = self.W_hy @ h + self.b_y
        prob  = _sigmoid(logit[0])

        cache = {"xs": xs, "hs": hs, "pre_acts": pre_acts, "prob": prob}
        return prob, cache

    def backward(self, cache: dict, label: int):
        """
        BPTT for binary cross-entropy loss.

        Loss = -[y log p + (1-y) log(1-p)]
        dL/d_logit = p - y  (sigmoid + BCE gradient collapses nicely)

        Returns a dict of gradients keyed by parameter name.
        """
        xs      = cache["xs"]
        hs      = cache["hs"]
        pre_acts = cache["pre_acts"]
        prob    = cache["prob"]
        T       = len(xs)

        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        db_h  = np.zeros_like(self.b_h)
        dW_hy = np.zeros_like(self.W_hy)
        db_y  = np.zeros_like(self.b_y)

        # gradient of loss w.r.t. logit
        d_logit = prob - label                    # scalar
        dW_hy  += d_logit * hs[-1].reshape(1, -1)
        db_y   += d_logit

        # backprop into the final hidden state
        dh = self.W_hy.T.flatten() * d_logit     # shape (hidden_size,)

        # BPTT through time
        for t in reversed(range(T)):
            # gradient through tanh: d(tanh)/d(pre) = 1 - tanh^2
            dtanh = (1.0 - np.tanh(pre_acts[t]) ** 2) * dh

            dW_xh += np.outer(dtanh, xs[t])
            dW_hh += np.outer(dtanh, hs[t])   # hs[t] = h_{t-1}
            db_h  += dtanh

            # pass gradient back to previous hidden state
            dh = self.W_hh.T @ dtanh

        return {"W_xh": dW_xh, "W_hh": dW_hh, "b_h": db_h,
                "W_hy": dW_hy, "b_y": db_y}

    def update(self, grads: dict, lr: float):
        self.W_xh -= lr * grads["W_xh"]
        self.W_hh -= lr * grads["W_hh"]
        self.b_h  -= lr * grads["b_h"]
        self.W_hy -= lr * grads["W_hy"]
        self.b_y  -= lr * grads["b_y"]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def _random_orthogonal(n: int) -> np.ndarray:
    """Return a random orthogonal n×n matrix via QR decomposition."""
    Q, _ = np.linalg.qr(np.random.randn(n, n))
    return Q
