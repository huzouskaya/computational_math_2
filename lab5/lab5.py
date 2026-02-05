import numpy as np
import pandas as pd

def sqrt_method(A, n):
    """
    Метод квадратного корня
    s_{i, i} = sqrt(a_{i, i} - sum_{k = 1}^{i - 1}(s_{k, i}^2)), i >= 1
    s_{i, j} = (a_{i, j} - sum_{k = 1}^{i - 1}(s_{k, i}*s_{k, j})) / s_{i, i}, j > i
    s_{j, i} = 0 (i > j)
    """
    S = np.zeros((n, n))
    
    for i in range(n):
        S[i, i] = np.sqrt(A[i, i] - sum(S[k, i]**2 for k in range(i)))
        
        for j in range(i + 1, n):
            S[i, j] = (A[i, j] - sum(S[k, i] * S[k, j] for k in range(i))) / S[i, i]
    
    return S

def forward(S, b, n):
    """
    Прямая подстановка S*y = b
    y_i = (b_i - sum_{k = 1}^{i - 1}(s_{k, i} * y_k)) / s_{i, i}
    """
    y = np.zeros(n)
    
    for i in range(n):
        y[i] = (b[i] - sum(S[k, i] * y[k] for k in range(i))) / S[i, i]
    
    return y

def backward(S, y, n):
    """
    Обратная подстановка для решения Sx = y
    x_i = (y_i - sum_{k = i + 1}^n(s_{i, k} * x_k)) / s_{i, i}
    """
    x = np.zeros(n)
    
    for i in range(n-1, -1, -1):
        x[i] = (y[i] - sum(S[i, k] * x[k] for k in range(i+1, n))) / S[i, i]
    
    return x

def print_matrix(title, matrix, decimals=4):
    df = pd.DataFrame(matrix)
    print(f"\n{title}:")
    print(df.round(decimals))

if __name__ == "__main__":
    n = 12
    A = np.random.randint(-10, 10, size=(n, n)).astype(float)
    A = A.T @ A + n * np.eye(n)
    b = np.random.randint(-10, 10, size=(n, 1)).astype(float)
    
    S = sqrt_method(A, n)
    y = forward(S, b.flatten(), n)
    x = backward(S, y, n)
    
    print_matrix("Матрица A", A)
    print_matrix("Вектор b", b)
    print_matrix("Матрица S", S)
    print_matrix("Решение x", x.reshape(-1, 1))
    
    print(f"\nМаксимальная разница S*S - A: {np.max(np.abs(S.T @ S - A)):.6e}")
    print(f"Проверка max(abs(A*x - b)): {np.max(np.abs(A @ x - b.flatten())):.6e}")