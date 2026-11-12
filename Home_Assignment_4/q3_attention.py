"""CS5760 Homework 4, Part II Q3: scaled dot-product attention."""
import numpy as np

def scaled_dot_product_attention(Q, K, V):
    """Return softmax(Q @ K.T / sqrt(d_k)) and its weighted sum of V."""
    Q, K, V = map(lambda a: np.asarray(a, dtype=float), (Q, K, V))
    if Q.ndim != 2 or K.ndim != 2 or V.ndim != 2 or Q.shape[1] != K.shape[1] or K.shape[0] != V.shape[0]:
        raise ValueError("Expected compatible two-dimensional Q, K, and V matrices")
    scores = Q @ K.T / np.sqrt(K.shape[1])
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    return weights, weights @ V

if __name__ == "__main__":
    Q = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])
    K = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])
    V = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    weights, output = scaled_dot_product_attention(Q, K, V)
    print("Attention weights:\n", np.round(weights, 3))
    print("Final output:\n", np.round(output, 3))
