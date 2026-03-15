import numpy as np
from src.rnn import VanillaRNN


def accuracy(model: VanillaRNN, sequences, labels) -> float:
    correct = 0
    for seq, label in zip(sequences, labels):
        prob, _ = model.forward(seq)
        pred = int(prob >= 0.5)
        correct += int(pred == label)
    return correct / len(sequences)


def inspect(model: VanillaRNN, sequences, labels, n: int = 8):
    """Print a few predictions alongside ground truth."""
    print(f"\n{'Sequence':<30}  {'True':>5}  {'Pred':>5}  {'Prob':>6}")
    print("-" * 52)
    for seq, label in zip(sequences[:n], labels[:n]):
        prob, _ = model.forward(seq)
        pred = int(prob >= 0.5)
        mark = "" if pred == label else " WRONG"
        print(f"{str(seq.tolist()):<30}  {label:>5}  {pred:>5}  {prob:>6.3f}{mark}")
