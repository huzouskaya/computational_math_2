import numpy as np
import pandas as pd

def simple_iteration(A, b, n, eps=1e-16, max_iter=1000):
    """
    Метод простой итерации
    x_i^{(k+1)} = Σ_{j=1}^n α_{ij} x_j^{(k)} + β_i
    где α_{ij} = -a_ij/a_ii (при i≠j), α_{ii} = 0
    β_i = b_i/a_ii
    """
    alpha = np.zeros((n, n))
    beta = np.zeros(n)
    
    for i in range(n):
        beta[i] = b[i] / A[i, i]
        for j in range(n):
            if i != j:
                alpha[i, j] = -A[i, j] / A[i, i]
    
    x = np.zeros(n)
    
    for k in range(max_iter):
        x_new = np.zeros(n)
        for i in range(n):
            x_new[i] = beta[i] + sum(alpha[i, j] * x[j] for j in range(n))
        
        if max(abs(x_new[i] - x[i]) for i in range(n)) < eps:
            return x_new, k + 1, eps
        x = x_new
    
    return x, max_iter, max(abs(x_new[i] - x[i]) for i in range(n))

def zeidel(A, b, n, eps=1e-16, max_iter=10000):
    """
    Метод Зейделя
    x_i^{(k+1)} = Σ_{j<i} α_{ij} x_j^{(k+1)} + Σ_{j>i} α_{ij} x_j^{(k)} + β_i
    где α_{ij} = -a_ij/a_ii (при i≠j)
    β_i = b_i/a_ii
    """
    alpha = np.zeros((n, n))
    beta = np.zeros(n)
    
    for i in range(n):
        beta[i] = b[i] / A[i, i]
        for j in range(n):
            if i != j:
                alpha[i, j] = -A[i, j] / A[i, i]
    
    x = np.zeros(n)
    
    for k in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            sum_j_lt_i = sum(alpha[i, j] * x[j] for j in range(i))
            sum_j_gt_i = sum(alpha[i, j] * x_old[j] for j in range(i+1, n))
            x[i] = sum_j_lt_i + sum_j_gt_i + beta[i]
        
        if max(abs(x[i] - x_old[i]) for i in range(n)) < eps:
            return x, k + 1, eps
    
    return x, max_iter, max(abs(x[i] - x_old[i]) for i in range(n))

def print_matrix(title, matrix):
    df = pd.DataFrame(matrix)
    print(f"\n{title}:")
    print(df.round(6))

def print_vector(title, vector):
    df = pd.DataFrame(vector.reshape(-1, 1), columns=[''])
    print(f"\n{title}:")
    print(df.round(6))

if __name__ == "__main__":
    n = 100
    A = np.random.randint(-100, 100, size=(n, n)) 
    for i in range(n):
        A[i, i] = sum(abs(A[i, j]) for j in range(n) if j != i) + 1
    b = np.random.randint(-100, 100, size=n)
    
    print("\nМетод простой итерации")
    # x_i^(k+1) = β_i + Σ_{j=1}^n α_{ij} x_j^(k)
    x, k, eps = simple_iteration(A, b, n)
    print(f"Итераций: {k}")
    print(f"Точность: {eps:.2e}")
    print(f"max|A*x - b|: {max(abs((A @ x - b)[i]) for i in range(n)):.2e}")
    
    print("\nМетод Зейделя")
    # x_i^(k+1) = Σ_{j<i} α_{ij} x_j^(k+1) + Σ_{j>i} α_{ij} x_j^(k) + β_i
    x_, k_, eps_ = zeidel(A, b, n)
    print(f"Итераций: {k_}")
    print(f"Точность: {eps_:.2e}")
    print(f"max|A*x - b|: {max(abs((A @ x_ - b)[i]) for i in range(n)):.2e}")
    
    print(f"Разница между решениями: {max(abs(x[i] - x_[i]) for i in range(n)):.2e}")
    
    print_matrix("Матрица A", A)
    print_vector("Вектор b", b)
    print_vector("Решение методом простой итерации", x)
    print_vector("Решение методом Зейделя", x_)
