import numpy as np
import pandas as pd

def householder_qr_simple(A, n):
    """
    QR-разложение методом отражений
    """
    R = A.copy().astype(float)
    Q = np.eye(n)
    
    for i in range(n-1):
        x = R[i:, i]
        e1 = np.zeros_like(x)
        e1[0] = 1
        
        v = x + np.sign(x[0]) * np.linalg.norm(x) * e1
        v = v / np.linalg.norm(v)
        
        R[i:, i:] = R[i:, i:] - 2 * np.outer(v, v @ R[i:, i:])
        Q[:, i:] = Q[:, i:] - 2 * np.outer(Q[:, i:] @ v, v)
    
    return Q, R

def solve_system_qr(A, b, n):
    Q, R = householder_qr_simple(A, n)
    y = Q.T @ b
    x = np.linalg.solve(R, y)
    return x, Q, R

def print_results(A, b, x, Q, R, n):
    print_matrix("Исходная матрица A", A)
    print_vector("b", b)
    print_matrix("Ортогональная матрица Q", Q)
    print_matrix("Верхнетреугольная матрица R", R)
    print_vector("x", x.reshape(-1, 1))

    print(f"Q*R - A (максимальная ошибка): {np.max(np.abs(Q @ R - A)):.2e}")
    print(f"Q^T*Q - I (ортогональность): {np.max(np.abs(Q.T @ Q - np.eye(n))):.2e}")
    print(f"A*x - b (погрешность): {np.max(np.abs(A @ x - b.flatten())):.2e}")

def print_matrix(title, matrix, decimals=4):
    df = pd.DataFrame(matrix)
    print(f"\n{title}:")
    print(df.round(decimals))

def print_vector(title, vector, decimals=4):
    df = pd.DataFrame(vector.reshape(-1, 1), columns=[''])
    print(f"\n{title}:")
    print(df.round(decimals))

if __name__ == "__main__":
    n = 6
    A = np.random.randint(-10, 10, size=(n, n)).astype(float)
    A = A.T @ A + n * np.eye(n)
    b = np.random.randint(-10, 10, size=(n, 1)).astype(float)
    
    x, Q, R = solve_system_qr(A, b.flatten(), n)
    
    print_results(A, b, x, Q, R, n)