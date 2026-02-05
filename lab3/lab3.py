# Метод Гаусса с выбором максимального элемента по матрице
import numpy as np

def norm_1(A):
    return np.max(np.sum(np.abs(A), axis=0))

def norm_infty(A):
    return np.max(np.sum(np.abs(A), axis=1))

def mu(A, n):
    norm_A = norm_infty(A)
    norm_inv_A = 0
    
    for k in range(n):
        e = np.zeros(n)
        e[k] = 1.0
        try:
            col = gauss_full_pivoting(A, e, n)
            norm_col = norm_infty(col.reshape(1, -1))
            norm_inv_A = max(norm_inv_A, norm_col)
        except:
            return float('inf')
        
    print("Норма исходной матрицы: ", norm_A, "\nНорма обратной матрицы: ", norm_inv_A)
    
    return norm_A * norm_inv_A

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

def gauss_full_pivoting(A, b, n):
    Ab = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])
    col_swaps = list(range(n))
    
    for i in range(n):
        max_val = -1
        max_row = i
        max_col = i
        
        for row in range(i, n):
            for col in range(i, n):
                if abs(Ab[row, col]) > max_val:
                    max_val = abs(Ab[row, col])
                    max_row = row
                    max_col = col
        
        if max_row != i:
            for col in range(n + 1):
                Ab[i, col], Ab[max_row, col] = Ab[max_row, col], Ab[i, col]
        
        if max_col != i:
            for row in range(n):
                Ab[row, i], Ab[row, max_col] = Ab[row, max_col], Ab[row, i]
            col_swaps[i], col_swaps[max_col] = col_swaps[max_col], col_swaps[i]
        
        for j in range(i + 1, n):
            factor = Ab[j, i] / Ab[i, i]
            for k in range(i, n + 1):
                Ab[j, k] -= factor * Ab[i, k]
    
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        s = 0
        for j in range(i + 1, n):
            s += Ab[i, j] * x[j]
        x[i] = (Ab[i, n] - s) / Ab[i, i]
    
    x_final = np.zeros(n)
    for i in range(n):
        x_final[col_swaps[i]] = x[i]
    
    return x_final

n = 6
A = np.random.randint(-10, 10, size=(n, n)).astype(float)
b = np.random.randint(-10, 10, size=(n, 1)).astype(float)
det = det_gauss(A, n)

# проверка вырожденности
isDetNeqZero = True
if abs(det) < 1e-10:
    isDetNeqZero = False
else:
    print("Определитель матрицы: ", det)

# проверка числа обусловленности
mu = mu(A, n)

if mu < n * 10 and isDetNeqZero:
    x = gauss_full_pivoting(A, b, n)
    print("Решение:", x)
elif not isDetNeqZero:
    print("Матрица вырождена")
else:
    print("Число обусловленности слишком велико: ", mu)

