import numpy as np
from data.tasks import generate_parity_dataset, train_test_split
from src.rnn import VanillaRNN
from src.train import train
from src.evaluate import accuracy, inspect

np.random.seed(0)

# --- data ---
sequences, labels = generate_parity_dataset(n_samples=2000, min_len=2, max_len=6)
train_seqs, train_labels, test_seqs, test_labels = train_test_split(sequences, labels)

print(f"Train: {len(train_seqs)} sequences  |  Test: {len(test_seqs)}")
print(f"Baseline (always predict 0): {100 * (1 - test_labels.mean()):.1f}% accuracy\n")

# --- model ---
model = VanillaRNN(input_size=1, hidden_size=8)

# --- train ---
train(model, train_seqs, train_labels, epochs=50, lr=0.1)

# --- evaluate ---
train_acc = accuracy(model, train_seqs, train_labels)
test_acc  = accuracy(model, test_seqs,  test_labels)
print(f"\nTrain accuracy: {100 * train_acc:.1f}%")
print(f"Test  accuracy: {100 * test_acc:.1f}%")

inspect(model, test_seqs, test_labels)
