import numpy as np

def solve(A, b, n, eps=1e-16, max_iter=1000):
    """
    Метод простой итерации и метод Зейделя
    """
    alpha = np.zeros((n, n))
    beta = np.zeros(n)
    
    for i in range(n):
        # β_i = b_i/a_ii
        beta[i] = b[i] / A[i, i]
        for j in range(n):
            if i != j:
                # α_{ij} = -a_ij/a_ii (при i≠j)
                alpha[i, j] = -A[i, j] / A[i, i]
    
    x_j = np.zeros(n)
    x_z = np.zeros(n)
    
    k_j = max_iter
    k_z = max_iter
    
    for k in range(max_iter):
        x_j_old = x_j.copy()
        x_z_old = x_z.copy()
        
        x_j_new = np.zeros(n)
        # x_i^{(k+1)} = Σ_{j=1}^n α_{ij} x_j^{(k)} + β_i
        for i in range(n):
            x_j_new[i] = beta[i] + sum(alpha[i, j] * x_j_old[j] for j in range(n))
        
        x_z_new = x_z_old.copy()
        # x_i^{(k+1)} = Σ_{j<i} α_{ij} x_j^{(k+1)} + Σ_{j>i} α_{ij} x_j^{(k)} + β_i
        for i in range(n):
            sum_lt = sum(alpha[i, j] * x_z_new[j] for j in range(i))
            sum_gt = sum(alpha[i, j] * x_z_old[j] for j in range(i+1, n))
            x_z_new[i] = sum_lt + sum_gt + beta[i]
        
        diff_j = np.max(np.abs(x_j_new - x_j_old))
        diff_z = np.max(np.abs(x_z_new - x_z_old))

        x_j, x_z = x_j_new, x_z_new

        k_j = k + 1 if k_j == max_iter and diff_j < eps else k_j
        k_z = k + 1 if k_z == max_iter and diff_z < eps else k_z

        if k_j < max_iter and k_z < max_iter:
            break
    
    return x_j, k_j, x_z, k_z

import numpy as np

def sor(A, b, n, omega, eps=1e-16, max_iter=10000):
    """
    Метод последовательной релаксации
    
    x_i^{(k+1)} = (1 - ω) * x_i^{(k)} + ω * (β_i + Σ_{j<i} α_{ij} x_j^{(k+1)} + Σ_{j>i} α_{ij} x_j^{(k)})
    где:
        α_{ij} = -A[i,j] / A[i,i]  (i ≠ j)
        β_i    =  b[i]   / A[i,i]
    
    omega — параметр релаксации (0 < omega < 2),
    """
    x = np.zeros(n)
    k = max_iter

    alpha = np.zeros((n, n))
    beta = np.zeros(n)
    for i in range(n):
        beta[i] = b[i] / A[i, i]
        for j in range(n):
            if i != j:
                alpha[i, j] = -A[i, j] / A[i, i]
                
    for it in range(k):
        x_old = x.copy()
        for i in range(n):
            sum_lt = sum(alpha[i, j] * x[j] for j in range(i))
            sum_gt = sum(alpha[i, j] * x_old[j] for j in range(i+1, n))
            x_new = sum_lt + sum_gt + beta[i]
            x[i] = (1 - omega) * x_old[i] + omega * x_new

        diff = np.max(np.abs(x - x_old))
        if diff < eps:
            k = it + 1
            break

    return x, k

if __name__ == "__main__":
    n = 50
    A = np.random.randint(-10, 10, size=(n, n)) 
    for i in range(n):
        A[i, i] = sum(abs(A[i, j]) for j in range(n) if j != i) + 1
    b = np.random.randint(-10, 10, size=n)
    
    x_j, k_j, x_z, k_z = solve(A, b, n)
    
    print(f"Метод простой итерации: {k_j} итераций")
    print(f"max|Ax - b|: {max(abs((A @ x_j - b)[i]) for i in range(n)):.2e}")
    print(f"\nМетод Зейделя: {k_z} итераций")
    print(f"max|Ax - b|: {max(abs((A @ x_z - b)[i]) for i in range(n)):.2e}")
    print(f"\nМетод последовательной релаксации")
    omegas = [0.8, 1.0, 1.2, 1.4, 1.6, 1.8]
    print(f"{'omega':<6} | {'Итерации':<10} | {'max|Ax-b|':<12}")
    for omega in omegas:
        x, k = sor(A, b, n, omega=omega)
        residual = np.max(np.abs(A @ x - b))
        print(f"{omega:<6.1f} | {k:<10} | {residual:<12.2e}")

