import numpy as np
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'lab11')))
from lab11 import rotation

def richardson(A, b, n, k_iter=5, epsilon=1e-12, max_blocks=20):
    """
    Метод Ричардсона с переменным шагом.
    """
    eigenvals = rotation(A)
    lambda_min = eigenvals[0]
    lambda_max = eigenvals[-1]

    # τ_0 = 2 / (λ_min + λ_max)
    tau_0 = 2.0 / (lambda_min + lambda_max)

    # q = λ_min / λ_max
    q = lambda_min / lambda_max

    # ρ_0 = (1 - q) / (1 + q)
    rho_0 = (1 - q) / (1 + q)

    x = np.zeros_like(b)
    k = 0
    
    # n_opt >= ln(2 / ε) / ln(1 / β)
    # β = (1 - √q)/(1 + √q)
    beta = (1 - np.sqrt(q)) / (1 + np.sqrt(q))
    n_opt = int(np.ceil(np.log(2 / epsilon) / np.log(1 / beta)))
    print("n_opt: ", n_opt)

    for _ in range(max_blocks):
        for _ in range(n_opt):
            k += 1

            # ν_k = cos( (2k - 1) π / (2n) )
            nu_k = np.cos((2 * k - 1) * np.pi / (2 * n_opt))

            # τ_k = τ_0 / (1 + ρ_0 * ν_k)
            tau_k = tau_0 / (1 + rho_0 * nu_k)

            # (x^(k+1) - x^(k)) / τ_k + A x^(k) = b
            # ⇒ x^(k+1) = x^(k) + τ_k * (b - A x^(k))
            residual = b - A @ x
            x = x + tau_k * residual

        residual_norm = np.linalg.norm(b - A @ x)
        print(f"После {k} итераций точность: {residual_norm:.2e}")
        
        if residual_norm < epsilon:
            print("Требуемая точность достигнута.")
            break
    else:
        print("Достигнуто максимальное число блоков. Точность не достигнута.")

    return x, k

n = 2
A = np.array([[2, 1], [1, 2]])
b = [4, 5]

# n = 20
# M = np.random.randint(-10, 10, size=(n, n))
# A = M.T @ M + np.eye(n) * n
# for i in range(n):
#     A[i, i] = sum(abs(A[i, j]) for j in range(n) if j != i) + 1
# b = np.random.randint(-10, 10, size=n)

print("A:", A)
print("b:", b)
x, total_iter = richardson(A, b, n, k_iter=5)
print(f"\nИтоговое количество итераций: {total_iter}")
print(f"max(abs(Ax - b)): {max(abs(A @ x - b)):.2e}")