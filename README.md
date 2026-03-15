# Learning to Reason with Small Models — Vanilla RNN in pure NumPy

A from-scratch implementation of a vanilla RNN trained on the **parity task**: given a binary sequence of variable length, predict whether the number of 1s is odd or even (i.e., compute XOR across the whole sequence).

## Why this task?

Parity is the canonical example of a problem that *requires* sequential state. A feedforward network with fixed-size input can't solve it for arbitrary lengths — it has no way to accumulate information across time. An RNN can, because it passes a hidden state from step to step. Training one to solve parity from scratch is a clean way to show that the recurrent structure is doing real work, not just memorising fixed patterns.

## Model

Vanilla RNN with a single hidden layer and a sigmoid output head:

```
h_t = tanh(W_xh @ x_t + W_hh @ h_{t-1} + b_h)
y   = sigmoid(W_hy @ h_T + b_y)
```

- `x_t` — input bit at timestep t (scalar, treated as a 1-d vector)
- `h_t` — hidden state, size 8
- `h_T` — final hidden state after consuming the full sequence
- `y`   — probability that the sequence has odd parity

## Training

Binary cross-entropy loss with online SGD (one gradient update per sequence).

Gradients are computed manually via **backpropagation through time (BPTT)**:

```
dL/d_logit = p - y                          (BCE + sigmoid gradient)
dh_T       = W_hy^T * dL/d_logit

# then unroll backwards through time:
for t = T-1 ... 0:
    dtanh_t = (1 - tanh(pre_t)^2) * dh_t   (gradient through tanh)
    dW_xh  += outer(dtanh_t, x_t)
    dW_hh  += outer(dtanh_t, h_{t-1})
    dh_{t-1} = W_hh^T @ dtanh_t
```

No autograd — every gradient is written out explicitly.

## Results

With hidden size 8 and 1600 training sequences (lengths 3–12), the model reaches ~98% test accuracy after 30 epochs. The baseline (always predicting even parity) is ~50%.

## Structure

```
data/
  tasks.py       dataset generation (parity sequences + labels)
src/
  rnn.py         forward pass, BPTT gradients, SGD update
  train.py       training loop
  evaluate.py    accuracy + prediction inspector
main.py          entry point
```

## Running

```bash
python main.py
```

No dependencies beyond NumPy.

## Limitations and extensions

- **Vanishing gradients**: for long sequences, gradients shrink exponentially as they travel back through tanh. An LSTM or GRU fixes this with gating — the forget/input gates give the gradient a direct path through time.
- **Online SGD**: mini-batching would speed things up and stabilise gradients, but requires padding variable-length sequences.
- **Task complexity**: parity is solvable but simple. A natural next step would be multi-digit binary addition, which requires the model to learn carry propagation — a harder reasoning chain.
