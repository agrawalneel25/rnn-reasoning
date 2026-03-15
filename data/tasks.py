import numpy as np


def generate_parity_dataset(n_samples: int, min_len: int = 3, max_len: int = 10, seed: int = 42):
    """
    Generate binary sequences with their parity labels.

    Parity = XOR of all bits = 1 if odd number of 1s, else 0.
    This task requires a model to track state across the whole sequence,
    which is exactly what RNNs are built for.

    Returns sequences as a list (variable length) and labels as an array.
    """
    rng = np.random.default_rng(seed)
    sequences = []
    labels = []

    for _ in range(n_samples):
        length = rng.integers(min_len, max_len + 1)
        seq = rng.integers(0, 2, size=length)
        label = int(np.sum(seq) % 2)
        sequences.append(seq)
        labels.append(label)

    return sequences, np.array(labels)


def train_test_split(sequences, labels, test_ratio: float = 0.2, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(sequences)
    idx = rng.permutation(n)
    split = int(n * (1 - test_ratio))
    train_idx, test_idx = idx[:split], idx[split:]

    train_seqs = [sequences[i] for i in train_idx]
    test_seqs  = [sequences[i] for i in test_idx]

    return train_seqs, labels[train_idx], test_seqs, labels[test_idx]
