import numpy as np
from src.rnn import VanillaRNN


def train(model: VanillaRNN, sequences, labels, epochs: int = 30, lr: float = 0.01):
    """
    Online SGD — one update per sequence.

    Mini-batching would help in practice, but online updates
    are cleaner to read and sufficient here.
    """
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        # shuffle each epoch so order doesn't matter
        idx = np.random.permutation(len(sequences))

        for i in idx:
            seq, label = sequences[i], labels[i]

            prob, cache = model.forward(seq)

            # binary cross-entropy
            prob_clipped = np.clip(prob, 1e-7, 1 - 1e-7)
            loss = -(label * np.log(prob_clipped) + (1 - label) * np.log(1 - prob_clipped))
            total_loss += loss

            grads = model.backward(cache, label)

            # clip to stop the occasional exploding gradient derailing training
            for key in grads:
                np.clip(grads[key], -5.0, 5.0, out=grads[key])

            model.update(grads, lr)

        if epoch % 5 == 0 or epoch == 1:
            avg_loss = total_loss / len(sequences)
            print(f"Epoch {epoch:3d}/{epochs}  |  avg loss: {avg_loss:.4f}")
