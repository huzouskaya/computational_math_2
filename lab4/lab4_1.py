import numpy as np
import pandas as pd

def det(A, n):
    Ab = A.copy().astype(float)
    det = 1.0
    
    for i in range(n):
        max_row = i + np.argmax(np.abs(Ab[i:, i]))
        if max_row != i:
            Ab[[i, max_row]] = Ab[[max_row, i]]
            det *= -1
        
        if np.abs(Ab[i, i]) < 1e-12:
            return 0.0
        
        det *= Ab[i, i]
        
        for j in range(i + 1, n):
            factor = Ab[j, i] / Ab[i, i]
            Ab[j, i:] -= factor * Ab[i, i:]
    
    return det

def isZeroMinor(A, n):
    """Проверка что все главные миноры ненулевые"""
    for i in range(1, n + 1):
        minor = det(A[:i, :i], i)
        if abs(minor) < 1e-12:
            return True
    return False

def lu(A, n):
    """
    LU-разложение
    
    u_{i, j} = a_{i, j} - sum_{k = 1}^{i - 1}(l_{i, k} * u_{k, j}), j = 1..n
    l_{j, i} = frac{1}{u_{i, i}} * (a_{j, i} - sum_{k = 1}^{i - 1}(l_{j, k} * u_{k, i})), j = i+1..n
    """
    L = np.zeros((n, n))
    U = np.zeros((n, n))
    
    for i in range(n):
        for j in range(i, n):
            U[i, j] = A[i, j] - sum(L[i, k] * U[k, j] for k in range(i))
        
        for j in range(i + 1, n):
            L[j, i] = (A[j, i] - sum(L[j, k] * U[k, i] for k in range(i))) / U[i, i]
        
        L[i, i] = 1.0
    
    return L, U

def forward(L, b, n):
    """
    Прямая подстановка для решения Ly = b
    y_i = b_i - sum_{p = 1}^{i - 1}(l_{i, p} * y_p), i = 1..n;
    """
    y = np.zeros(n)
    
    for i in range(n):
        y[i] = b[i] - sum(L[i, p] * y[p] for p in range(i))
    
    return y

def backward(U, y, n):
    """
    Обратная подстановка для решения Ux = y
    x_{n - i} = frac{1}{u_{n - i, n - i}} * (y_{n - i} - sum_{p = 0}^{i - 1}(u_{n - i, n - p} * x_{n - p})
    """
    x = np.zeros(n)
    
    for i in range(n-1, -1, -1):
        x[i] = y[i]
        for j in range(i+1, n):
            x[i] -= U[i, j] * x[j]
        x[i] /= U[i, i]
    
    return x

def print_matrix(title, matrix, decimals=4):
    df = pd.DataFrame(matrix)
    print(f"\n{title}:")
    print(df.round(decimals))


if __name__ == "__main__":
    n = 11
    A = np.random.randint(-10, 10, size=(n, n)).astype(float)
    b = np.random.randint(-10, 10, size=(n, 1)).astype(float)
    
    print_matrix("Матрица A", A)
    print_matrix("Вектор b", b)
    if not isZeroMinor(A, n):
        L, U = lu(A, n)
        y = forward(L, b.flatten(), n)
        x = backward(U, y, n)
        print_matrix("Матрица L", L)
        print_matrix("Матрица U", U)
        print_matrix("Решение x", x.reshape(-1, 1))
        print(f"\nМаксимальная разница L*U - A: {np.max(np.abs(L @ U - A))}")
        print(f"Проверка max(abs(A*x - b)): {np.max(np.abs(A @ x - b.flatten())):.6e}")
    else:
        print("Условие существования LU-разложения не выполнено")