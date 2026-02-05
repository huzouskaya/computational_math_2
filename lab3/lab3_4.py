import numpy as np
import pandas as pd

def norm_1(A):
    return np.max(np.sum(np.abs(A), axis=0))

def norm_infty(A):
    return np.max(np.sum(np.abs(A), axis=1))

def det(A, n):
    if n == 1:
        return A[0, 0]
    
    det_ = 0
    for j in range(n):
        minor = np.delete(np.delete(A, 0, axis=0), j, axis=1)
        det_ += ((-1) ** j) * A[0, j] * det(minor, n-1)
    
    return det_

def inverse_matrix(A, n):
    det_A = det(A, n)
    
    if abs(det_A) < 1e-10:
        raise ValueError("Матрица вырождена")
    
    C = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            minor = np.delete(np.delete(A, i, axis=0), j, axis=1)
            C[i, j] = ((-1) ** (i + j)) * det(minor, n-1)
    
    A_inv = C.T / det_A
    return A_inv

def mu(A, n):
    norm_A = norm_infty(A)
    
    try:
        A_inv = inverse_matrix(A, n)
        norm_inv_A = norm_infty(A_inv)
    except:
        return float('inf')
        
    print("Норма исходной матрицы: ", norm_A, "\nНорма обратной матрицы: ", norm_inv_A)
    
    return norm_A * norm_inv_A

def gauss(A, b, n):
    '''
    Метод Гаусса с выбором максимального элемента по всей матрице
    
    Прямой ход:
    m_ik = a_ik^(k - 1) / a_kk^(k - 1)
    a_ij^(k) = a_ij^(k - 1) - m_ik * a_kj^(k - 1) для j = k + 1, ..., n
    b_i^(k) = b_i^(k - 1) - m_ik * b_k^(k - 1)
    или
    for k = 1 to n - 1
        for i = k + 1 to n
            m_ik = a_ik / a_kk
            for j = k + 1 to n
                a_ij = a_ij - m_ik * a_kj
            b_i = b_i - m_ik * b_k
    Обратный ход:
    x_n = b_n^(n-1) / a_nn^(n-1)
    x_i = (b_i^(i-1) - sum( a_ij^(i-1)*x_j) / a_ii^(i-1) ) для i = n - 1, ..., 1
    '''
    b_flat = b.flatten()
    aug = [A[i].copy().tolist() + [b_flat[i]] for i in range(n)]
    
    col_order = list(range(n))
    
    print("Начальная матрица:")
    print_matrix(aug)
    
    for k in range(n):
        print(f"\n--- Шаг {k+1} ---")
        
        max_val = 0
        max_i, max_j = k, k
        for i in range(k, n):
            for j in range(k, n):
                if abs(aug[i][j]) > max_val:
                    max_val = abs(aug[i][j])
                    max_i, max_j = i, j
        
        print(f"Максимальный элемент: a[{max_i+1},{max_j+1}] = {aug[max_i][max_j]:.6f}")
        
        if max_i != k:
            aug[k], aug[max_i] = aug[max_i], aug[k]
            print(f"Перестановка строк {k+1} и {max_i+1}")
        
        if max_j != k:
            for i in range(n):
                aug[i][k], aug[i][max_j] = aug[i][max_j], aug[i][k]
            col_order[k], col_order[max_j] = col_order[max_j], col_order[k]
            print(f"Перестановка столбцов {k+1} и {max_j+1}")
        
        aug_old = [row.copy() for row in aug]
        
        for p in range(k, n+1):
            numerator = aug_old[k][p]
            denominator = aug_old[k][k]
            
            sum_num = 0
            sum_den = 0
            for r in range(k):
                sum_num += aug_old[r][p] * aug_old[k][r]
                sum_den += aug_old[r][k] * aug_old[k][r]
            
            if p == k:
                aug[k][p] = 1.0
            else:
                aug[k][p] = (numerator - sum_num) / (denominator - sum_den)
        
        for i in range(n):
            if i != k:
                for p in range(k, n+1):
                    aug[i][p] = aug_old[i][p] - aug[k][p] * aug_old[i][k]
        
        print_matrix(aug)
    
    x_temp = [aug[i][n] for i in range(n)]
    
    x = [0] * n
    for i in range(n):
        x[col_order[i]] = x_temp[i]
    
    print("\nРешение:")
    for i in range(n):
        print(f"x{i+1} = {x[i]:.8f}")
    
    return x

def print_matrix(matrix):
    columns = [f"x{j+1}" for j in range(len(matrix[0])-1)] + ["b"]
    data = [[f"{elem:.6f}" for elem in row] for row in matrix]
    df = pd.DataFrame(data, columns=columns)
    print(df)
    
def check(A, b, x):
    x_vector = np.array(x).reshape(-1, 1)
    Ax = A @ x_vector
    residual = Ax - b
    max_residual = np.max(np.abs(residual))
    
    return max_residual


if __name__ == "__main__":
    n = 6
    A = np.random.randint(-10, 10, size=(n, n)).astype(float)
    b = np.random.randint(-10, 10, size=(n, 1)).astype(float)
    det_ = det(A, n)
    
    isDetNeqZero = True
    if abs(det_) < 1e-10:
        isDetNeqZero = False
    else:
        print("Определитель матрицы: ", det_)

    mu_ = mu(A, n)
    if mu_ < n * 10 and isDetNeqZero:
        x = gauss(A, b, n)
        max_error = check(A, b, x)
        
        print(f"\nЧисло обусловленности: {mu_:.6f}")
        print(f"Точность решения: {max_error:.2e}")
    elif not isDetNeqZero:
        print("Матрица вырождена")
    else:
        print("Число обусловленности слишком велико: ", mu_)