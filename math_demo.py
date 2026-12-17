"""Linear algebra demonstrations for the syllabus."""
import numpy as np


def matrix_facts(A):
    """Rank, nullity and the eigenvalue link for a matrix."""
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    S = np.linalg.svd(A, compute_uv=False)
    rank = int(np.linalg.matrix_rank(A))
    eigenvalues = np.linalg.eigvalsh(A.T @ A)[::-1]  # of A^T A, largest first
    top = min(5, len(S))
    return {
        "rows": m, "columns": n, "rank": rank,
        "nullity": n - rank,  # Rank-Nullity Theorem: rank + nullity = n
        "singular_values": S, "top_sigma": S[:top],
        "sqrt_eigenvalues": np.sqrt(np.clip(eigenvalues[:top], 0, None)),
    }


def gaussian_elimination(A, b):
    """Solve Ax = b using partial pivoting and back substitution."""
    M = np.column_stack([A, b]).astype(float)
    n = len(b)
    for col in range(n):
        pivot = col + int(np.argmax(np.abs(M[col:, col])))
        if abs(M[pivot, col]) < 1e-12:
            raise ValueError("The system has no unique solution")
        M[[col, pivot]] = M[[pivot, col]]
        for row in range(col + 1, n):
            M[row] -= (M[row, col] / M[col, col]) * M[col]
    x = np.zeros(n)
    for row in range(n - 1, -1, -1):
        x[row] = (M[row, -1] - M[row, row + 1:n] @ x[row + 1:]) / M[row, row]
    return x
