# метод оптимального исключения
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

def det_gauss(A, n):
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

def inverse_matrix(A, n):
    det_A = det_gauss(A, n)
    
    if abs(det_A) < 1e-10:
        raise ValueError("Матрица вырождена")
    
    C = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            minor = np.delete(np.delete(A, i, axis=0), j, axis=1)
            C[i, j] = ((-1) ** (i + j)) * det_gauss(minor, n-1)
    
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

def optimal_elimination(A, b, n):
    '''
    Метод оптимального исключения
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
    Ab = [A[i].copy().tolist() + [b[i, 0]] for i in range(n)]
    
    print("Исходная расширенная матрица:")
    print_matrix(Ab)
    
    for k in range(n-1):
        print(f"\n--- Шаг {k+1} ---")
        
        for i in range(k+1, n):
            # m_ik = a_ik / a_kk
            m_ik = Ab[i][k] / Ab[k][k]
            print(f"m_{i+1}{k+1} = {Ab[i][k]:.3f} / {Ab[k][k]:.3f} = {m_ik:.3f}")
            
            for j in range(k+1, n+1):
                Ab[i][j] = Ab[i][j] - m_ik * Ab[k][j]
            
            Ab[i][k] = 0.0
        
        print_matrix(Ab)
    
    x = [0.0] * n
    
    for i in range(n-1, -1, -1):
        sum_ax = 0.0
        for j in range(i+1, n):
            sum_ax += Ab[i][j] * x[j]
        x[i] = (Ab[i][n] - sum_ax) / Ab[i][i]
        print(f"x{i+1} = ({Ab[i][n]:.3f} - {sum_ax:.3f}) / {Ab[i][i]:.3f} = {x[i]:.6f}")
    
    print("\nРешение:")
    for i in range(n):
        print(f"x{i+1} = {x[i]:.8f}")
    
    return x

def check(A, b, x):
    x_vector = np.array(x).reshape(-1, 1)
    
    Ax = A @ x_vector
    residual = Ax - b
    max_residual = np.max(np.abs(residual))
    
    return max_residual

def print_matrix(matrix):
    columns = [f"x{j+1}" for j in range(len(matrix[0])-1)] + ["b"]
    data = []
    for row in matrix:
        formatted_row = []
        for elem in row:
            if abs(elem) < 1e-10:
                formatted_row.append("0.0")
            else:
                formatted_row.append(f"{elem:.6f}")
        data.append(formatted_row)
    df = pd.DataFrame(data, columns=columns)
    print(df)


n = 7
A = np.random.randint(-10, 10, size=(n, n)).astype(float)
b = np.random.randint(-10, 10, size=(n, 1)).astype(float)
det_ = det_gauss(A, n)

# проверка вырожденности
isDetNeqZero = True
if abs(det_) < 1e-10:
    isDetNeqZero = False
else:
    print("Определитель матрицы: ", det_)

# проверка числа обусловленности
mu_ = mu(A, n)

if mu_ < n * 10 and isDetNeqZero:
    x = optimal_elimination(A, b, n)
    max_error = check(A, b, x)
    
    print(f"Число обусловленности: {mu_:.6f}")
    print(f"Точность решения: {max_error:.2e}")
    
elif not isDetNeqZero:
    print("Матрица вырождена")
else:
    print("Число обусловленности слишком велико: ", mu_)