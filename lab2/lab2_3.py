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
    Ab = [A[i].copy().tolist() + [b[i, 0]] for i in range(n)]
    
    print("Исходная матрица:")
    print_matrix(Ab)
    
    for k in range(n):
        print(f"\n--- Шаг {k+1} ---")
        
        denominator = Ab[k][k]
        for r in range(k):
            denominator -= Ab[r][k] * Ab[k][r]
        
        old_row_k = Ab[k].copy()
        
        for p in range(k, n + 1):
            numerator = old_row_k[p]
            for r in range(k):
                numerator -= Ab[r][p] * old_row_k[r]
            Ab[k][p] = numerator / denominator
        
        for i in range(k):
            old_row_i = Ab[i].copy()
            
            for p in range(k, n + 1):
                # a_{i p}^{(k+1)} = a_{i p}^{(k)} - a_{k+1 p}^{(k+1)} · a_{i k+1}^{(k)}
                Ab[i][p] = old_row_i[p] - Ab[k][p] * old_row_i[k]
            
            Ab[i][k] = 0.0
        
        for j in range(k):
            Ab[k][j] = 0.0
        
        print_matrix(Ab)

    x = [Ab[i][n] for i in range(n)]
    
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