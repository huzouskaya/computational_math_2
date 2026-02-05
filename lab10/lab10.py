import numpy as np
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'lab11')))
from lab11 import jacobi_rotation_eigenvalues

def richardson_method(A, b, n, epsilon=1e-6, max_iterations=1000):
    """
    Метод Ричардсона с переменным шагом
    """
    # λ_min, λ_max
    eigenvals = jacobi_rotation_eigenvalues(A)
    lambda_min = eigenvals[0]
    lambda_max = eigenvals[-1]

    # τ_0 = 2 / (λ_min + λ_max)
    tau_0 = 2.0 / (lambda_min + lambda_max)

    # q = λ_min / λ_max
    q = lambda_min / lambda_max

    # ρ_0 = (1 - q) / (1 + q)
    rho_0 = (1 - q) / (1 + q)

    # n_opt >= ln(2 / ε) / ln(1 / β)
    # β = (1 - √q)/(1 + √q)
    beta = (1 - np.sqrt(q)) / (1 + np.sqrt(q))
    n_opt = int(np.ceil(np.log(2 / epsilon) / np.log(1 / beta))) if beta > 0 else 10

    x = np.zeros_like(b)
    residuals = []

    for k in range(1, max_iterations):
        # ν_k = cos((2k-1)π / (2n))
        nu_k = np.cos((2 * k - 1) * np.pi / (2 * n))

        # τ_k = τ_0 / (1 + ρ_0 * ν_k)
        tau_k = tau_0 / (1 + rho_0 * nu_k)

        # (x^(k+1) - x^(k)) / τ_(k+1) + A x^(k) = b
        # => x^(k+1) = x^(k) + τ_k * (b - A x^(k))
        residual = b - A @ x
        x_new = x + tau_k * residual

        residuals.append(np.linalg.norm(residual))

        if np.linalg.norm(residual) < epsilon:
            print(f"Сходимость достигнута на итерации {k}")
            break

        x = x_new

    return x, residuals, k

n = 20
M = np.random.randint(-10, 10, size=(n, n))
A = M.T @ M + np.eye(n) * n
for i in range(n):
    A[i, i] = sum(abs(A[i, j]) for j in range(n) if j != i) + 1
b = np.random.randint(-10, 10, size=n)

print("A:", A)
print("b:", b)
x, res, iter = richardson_method(A, b, n, epsilon=1e-6)
print(f"Количество итераций: {iter}")
print("Невязка на последней итерации:", res[-1])
print("Решение x:", x)
print(f"max|Ax - b|: {max(abs((A @ x - b)[i]) for i in range(n)):.2e}")