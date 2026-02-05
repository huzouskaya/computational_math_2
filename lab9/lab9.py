import numpy as np

def gradient_descent(A, b, n, eps=1e-12, max_iter=1000000):
    """
    Метод градиентного спуска
    
    x^{(k+1)} = x^{(k)} - mu_k W_k^T r_k
    Ax^{(k)} - b = r_k
    mu_k = frac{(r_k, W W^T r_k)}{(W W^T r_k, W W^T r_k}
    W = frac{alpha f}{x}
    f = Ax - b
    """
    x = np.zeros(n)
    for k in range(max_iter):
        r = A @ x - b
        if np.max(np.abs(r)) < eps:
            return x, k

        Wt_r = A.T @ r
        WWt_r = A @ Wt_r
        mu = np.dot(r, WWt_r) / np.dot(WWt_r, WWt_r)

        x = x - mu * Wt_r
    return x, max_iter

n = 20
# M = np.random.randint(-10, 10, size=(n, n))
# A = M.T @ M + np.eye(n) * n
A = np.random.randint(-10, 10, size=(n, n))
for i in range(n):
    A[i, i] = sum(abs(A[i, j]) for j in range(n) if j != i) + 1
b = np.random.randint(-10, 10, size=n)
cond_A = np.linalg.cond(A)
print(f"Число обусловленности: {cond_A}")

x, k = gradient_descent(A, b, n)
residual = np.max(np.abs(A @ x - b))
print(f"Градиентный спуск: {k} итераций")
print(f"max|Ax - b| = {residual:.6e}")

