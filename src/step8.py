import torch
import torch.nn as nn
import numpy as np

def generate_sequences(num_samples=500, seq_len=10, freq=40, dt=0.01):
    X = []
    Y = []

    for _ in range(num_samples):
        t0 = np.random.uniform(0, 2*np.pi)
        t = t0 + np.arange(seq_len) * dt

        sine = np.sin(2 * np.pi * freq * t)
        cosin = np.cos(2 * np.pi * freq * t)

        X.append(sine.reshape(seq_len, 1))
        Y.append(cosin.reshape(seq_len, 1))

    return (np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32))

