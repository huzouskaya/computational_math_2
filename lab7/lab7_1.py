import numpy as np
import pandas as pd

def setQR(A, n):
    """
    QR-разложение методом отражений Хаусхолдера
    A = Q * R, где Q - ортогональная, R - верхняя треугольная
    """
    Q = np.eye(n)
    R = A.copy().astype(float)
    
    for k in range(n-1):
        x = R[k:, k]
        norm_x = np.linalg.norm(x)
        
        sign = 1 if x[0] >= 0 else -1
        
        e1 = np.zeros_like(x)
        e1[0] = 1
        v = x + sign * norm_x * e1
        
        norm_v = np.linalg.norm(v)
        
        if norm_v < 1e-12:
            continue
            
        v = v / norm_v
        
        H_k_sub = np.eye(len(x)) - 2 * np.outer(v, v)
        H_k = np.eye(n)
        H_k[k:, k:] = H_k_sub
        
        R = H_k @ R
        Q = Q @ H_k.T
    
    return Q, R

def solveQR(Q, R, b, n):
    """
    Решение системы линейных уравнений с использованием QR-разложения
    A x = b
    Q R x = b
    R x = Q* b = g
    x_n = frac{g_n}{r_{n,n}}
    x_i = frac{g_i - sum_{j = i+1}^n(r_{i,j} * x_j)}{r_{i,i}}
    На k-м шаге зануляем элементы под a_{k,k}^{(k-1)} и пересчитываем элементы строки справа и элементы подматрицы от a_{k,k} до a_{n,n}
    
    p^{(k)} = (0, 0, ..., p_k^{(k)}, p_{k+1}^{(k)}, ..., p_n^{(k)})^T
    p_k^{(k)} = a_{k,k}^{(k-1)} + T_k * sqrt(sum_{j=k}^n(a_{j,k}^{(k-1)})^2), где T_k = 1, a_{k,k}^{(k-1)} >= 0 и T_k = -1, a_{k,k}^{(k-1)} < 0 (символ Кронекера)
    p_l = a_{l,k}^{(k-1)}, l = k+1 .. n
    P_k: p_{i,j}^{(k)} = T_{i,j} - frac{2 * p_i^{(k)} * p_j^{(k)}}{sum_{l=k}^n(p_l^{(k)})^2}
    
    A_k = P_k * A_{k-1}
    a_{k,k}^{(k)} = -T_k * sqrt(sum_{l=k}^n(a_{l,k}^{(k-1)})^2);
    a_{i,j}^{(k)} = a_{i,j}^{(k-1)} - 2 * p_i^{(k)} * frac{sum_{l=k}^n(p_l^{(k)} * a_{l,j}^{(k-1)})}{sum_{l=k}^n(p_l^{(k)})^2}
    b_i^{(k)} = b_i^{(k-1)} - 2 * p_i^{(k)} * frac{sum_{l=k}^n(p_l^{(k)} * b_l^{(k-1)})}{sum_{l=k}^n(p_l^{(k)})^2}
    i = k .. n
    
    R = A_{n-1}
    Q = P_1 * P_2 * ... * P_{n-2} * P_{n-1}
    """
    y = Q.T @ b
    x = np.zeros(n)
    
    for i in range(n-1, -1, -1):
        x[i] = y[i]
        for j in range(i+1, n):
            x[i] -= R[i, j] * x[j]
        x[i] /= R[i, i]
    
    return x

def print_matrix(title, matrix, decimals=4):
    df = pd.DataFrame(matrix)
    print(f"\n{title}:")
    print(df.round(decimals))

def print_vector(title, vector, decimals=4):
    df = pd.DataFrame(vector.reshape(-1, 1))
    print(f"\n{title}:")
    print(df.round(decimals))

if __name__ == "__main__":
    n = 6
    A = np.random.randint(-10, 10, size=(n, n)).astype(float)
    A = A.T @ A + n * np.eye(n)
    b = np.random.randint(-10, 10, size=(n, 1)).astype(float)
    
    Q, R = setQR(A, n)
    x = solveQR(Q, R, b.flatten(), n)
    
    print_matrix("Матрица A", A)
    print_vector("Вектор b", b)
    print_matrix("Ортогональная матрица Q", Q)
    print_matrix("Верхняя треугольная матрица R", R)
    print_vector("Решение x", x.reshape(-1, 1))
    
    print(f"\nПроверки:")
    print(f"Q*R - A: {np.max(np.abs(Q @ R - A)):.6e}")
    print(f"Q^T*Q - I: {np.max(np.abs(Q.T @ Q - np.eye(n))):.6e}")
    print(f"Проверка max(abs(A*x - b)): {np.max(np.abs(A @ x - b.flatten())):.6e}")
    
    R_lower = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i > j:
                R_lower[i, j] = R[i, j]
    triangular_error = np.max(np.abs(R_lower))
    print(f"Максимальный элемент под диагональю R: {triangular_error:.6e}")