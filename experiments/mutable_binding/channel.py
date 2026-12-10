"""Section-wise GAMP proposals for sparse signed coordinate errors."""

import math

import numpy as np


def residual_moments(residual, variance, levels, log_prior):
    """Mean and variance of the error conditioned on the pseudo-observation."""
    difference = residual[..., None] - levels
    logits = log_prior - difference**2 / (2 * variance[..., None])
    probability = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probability /= probability.sum(axis=-1, keepdims=True)
    mean = probability @ levels
    error_variance = np.maximum(0, probability @ (levels * levels) - mean * mean)
    return mean, error_variance


class SparseChannelDecoder:
    def __init__(self, codebook, radius, magnitudes, damping=0.15):
        self.codebook = codebook
        self.slots, self.alphabet, self.width = codebook.shape
        self.radius = radius
        self.damping = damping
        self.scale = np.float32(math.sqrt(self.width))
        self.design = codebook.reshape(-1, self.width) / self.scale
        magnitudes = np.asarray(magnitudes, dtype=np.float32) / self.scale
        if not 0 <= damping < 1:
            raise ValueError("Damping must be in [0, 1)")
        if (not 0 < radius < self.width or not len(magnitudes)
                or not np.isfinite(magnitudes).all() or np.any(magnitudes <= 0)):
            raise ValueError("A sparse channel needs a positive radius and error magnitudes")
        fault_rate = radius / self.width
        self.levels = np.concatenate((np.zeros(1, dtype=np.float32), magnitudes, -magnitudes))
        self.log_prior = np.full(len(self.levels), math.log(fault_rate / (len(self.levels) - 1)),
                                 dtype=np.float32)
        self.log_prior[0] = math.log1p(-fault_rate)

    def __call__(self, state, iterations):
        slots, alphabet, width = self.slots, self.alphabet, self.width
        observed = state / self.scale
        beta = np.full((len(state), slots * alphabet), 1 / alphabet, dtype=np.float32)
        score = np.zeros_like(observed)
        assignment = np.zeros((len(state), slots), dtype=np.intp)
        found = np.zeros(len(state), dtype=bool)
        calls = 0

        for _ in range(iterations):
            active = np.flatnonzero(~found)
            if not len(active):
                break
            belief = beta[active]
            variance = np.maximum(
                (slots - np.sum(belief**2, axis=-1, keepdims=True)) / width, 1e-4
            )
            previous_score = score[active]
            innovation = observed[active] - belief @ self.design + variance * previous_score
            error, uncertainty = residual_moments(innovation, variance, self.levels, self.log_prior)
            measurement_score = (innovation - error) / variance
            score[active] = (1 - self.damping) * measurement_score + self.damping * previous_score
            information = np.maximum(
                np.mean((variance - uncertainty) / variance**2, axis=-1, keepdims=True),
                0.05 / variance,
            )
            logits = (belief * information + score[active] @ self.design.T).reshape(
                len(active), slots, alphabet
            )
            assignment[active] = logits.argmax(axis=-1)
            reconstructed = self.codebook[np.arange(slots), assignment[active]].sum(axis=1)
            found[active] = np.count_nonzero(reconstructed != state[active], axis=-1) <= self.radius

            probability = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probability /= probability.sum(axis=-1, keepdims=True)
            beta[active] = (
                (1 - self.damping) * probability.reshape(len(active), -1) + self.damping * belief
            )
            calls += len(active) * slots
        return assignment, found, calls
