import numpy as np
import pandas as pd

def setQR(A, n):
    """
    QR-разложение методом отражений
    """
    Q = np.eye(n)
    R = A.copy()
    
    for k in range(n-1):
        # T_k = 1 if a_{k, k}^{(k - 1)} >= 0, else -1
        T_k = 1 if R[k, k] >= 0 else -1
        
        # p_l = a_{l, k}^{(k - 1)} для l = k + 1 .. n, p_k = a_{k, k}^{(k - 1)} + T_k * sqrt(sum_{j = k}^n (a_{j, k}^{(k - 1)})^2)
        p = np.zeros(n)
        sum_squares = sum(R[j, k]**2 for j in range(k, n))
        for l in range(k, n):
            p[l] = R[l, k]
        p[k] = R[k, k] + T_k * np.sqrt(sum_squares)
        
        # P_k[i, j] = δ_ij - (2 * p_i * p_j) / sum_{l = k}^n (p_l^{(k)})^2
        P_k = np.eye(n)
        denominator = sum(p[l]**2 for l in range(k, n))
        for i in range(k, n):
            for j in range(k, n):
                P_k[i, j] = (1 if i == j else 0) - (2 * p[i] * p[j]) / denominator
        
        # A_k = P_k * A_{k - 1}
        R = P_k @ R
        Q = Q @ P_k
    
    return Q, R

def solveQR(Q, R, b, n):
    # g_i = sum_{j = 1}^n Q[j, i] * b_j (g = Q^T * b)
    g = np.array([sum(Q[j, i] * b[j] for j in range(n)) for i in range(n)])
    
    x = np.zeros(n)
    # x_n = g_n / r_{n, n}
    x[n-1] = g[n-1] / R[n-1, n-1]
    
    # x_i = (g_i - sum_{j = i + 1}^n r_{i, j} * x_j) / r_{i, i}
    for i in range(n-2, -1, -1):
        sum_val = sum(R[i, j] * x[j] for j in range(i+1, n))
        x[i] = (g[i] - sum_val) / R[i, i]
    
    return x

def print_matrix(title, matrix):
    df = pd.DataFrame(matrix)
    print(f"\n{title}:")
    print(df.round(4))

def print_vector(title, vector):
    df = pd.DataFrame(vector.reshape(-1, 1), columns=[''])
    print(f"\n{title}:")
    print(df.round(6))

if __name__ == "__main__":
    n = 50
    A = np.random.randint(-10, 10, size=(n, n))
    # A = A.T @ A + n * np.eye(n)
    b = np.random.randint(-10, 10, size=(n, 1))
    
    Q, R = setQR(A, n)
    x = solveQR(Q, R, b.flatten(), n)
    
    print_matrix("A", A)
    print_vector("b", b)
    print_matrix("Q", Q)
    print_matrix("R", R)
    print_vector("x", x.reshape(-1, 1))
    
    print(f"max|QR - A|: {np.max(np.abs(Q @ R - A))}")
    print(f"max|QᵀQ - I|: {np.max(np.abs(Q.T @ Q - np.eye(n)))}")
    
    max_lower = max(abs(R[i, j]) for i in range(n) for j in range(i))
    print(f"max|R_нижн|: {max_lower}")
    
    print(f"max|Ax - b|: {np.max(np.abs(A @ x - b.flatten()))}")