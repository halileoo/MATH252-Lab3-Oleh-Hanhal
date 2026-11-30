import numpy as np


def _complete_basis(Q, size):
    cols = [Q[:, i] for i in range(Q.shape[1])]
    for e in np.eye(size):
        if len(cols) == size:
            break
        v = e.copy()
        for _ in range(2):
            for c in cols:
                v -= (c @ v) * c
        norm = np.linalg.norm(v)
        if norm > 1e-10:
            cols.append(v / norm)
    return np.column_stack(cols)


def my_svd(A):
    A = np.asarray(A, dtype=float)
    m, n = A.shape

    eigvals, V = np.linalg.eigh(A.T @ A)
    order = np.argsort(eigvals)[::-1]              
    eigvals, V = eigvals[order], V[:, order]
    sigma = np.sqrt(np.clip(eigvals, 0, None))    

    thresh = max(m, n) * np.finfo(float).eps * max(eigvals[0], 0.0)
    r = min(int(np.sum(eigvals > thresh)), m, n)

    U_r = np.column_stack([A @ V[:, i] / sigma[i] for i in range(r)]) \
        if r > 0 else np.zeros((m, 0))

    U = _complete_basis(U_r, m)

    Sigma = np.zeros((m, n))
    k = min(m, n)
    Sigma[np.arange(k), np.arange(k)] = sigma[:k]

    return U, Sigma, V.T


def verify(A, name="A"):
    U, S, Vt = my_svd(A)
    A_rec = U @ S @ Vt
    print(f"--- {name} {np.shape(A)} ---")
    print("Sigma diag:", np.round(np.diag(S), 4))
    print("||A - U S V^T||_F       =", np.linalg.norm(A - A_rec))
    print("||U^T U - I||_F         =", np.linalg.norm(U.T @ U - np.eye(U.shape[1])))
    print("||V^T V - I||_F         =", np.linalg.norm(Vt @ Vt.T - np.eye(Vt.shape[0])))
    print("allclose(A, U S V^T)    =", np.allclose(A, A_rec))

    print("max |sigma - np.linalg.svd| =",
          np.max(np.abs(np.diag(S)[:min(A.shape)] - np.linalg.svd(A, compute_uv=False))))
    print()