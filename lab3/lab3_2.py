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

def gauss_elimination(A, b, n):
    '''
    Большая формула:
    a_{k+1 p}^{(k+1)} = frac{a_{k+1 p} - sum_{r=1}^k(a_{r p}^{(k)} cdot a_{k+1 r}^{(k)})}{a_{k+1 k+1}^{(k)} - sum_{r=1}^k(a_{r k+1}^{(k)} cdot a_{k+1 r}^{(k)})}
    
    Малая формула:
    a_{i p}^{(k+1)} = a_{i p}^{(k)} - a_{k+1 p}^{(k+1)} cdot a_{i k+1}^{(k)}
    '''
    b_flat = b.flatten()
    aug = [A[i].copy().tolist() + [b_flat[i]] for i in range(n)]
    
    print("Начальная матрица:")
    print_matrix(aug)
    
    for k in range(n):
        print(f"\n--- Шаг {k+1} ---")
        
        max_row = k
        for i in range(k+1, n):
            if abs(aug[i][k]) > abs(aug[max_row][k]):
                max_row = i
        
        if max_row != k:
            aug[k], aug[max_row] = aug[max_row], aug[k]
            print(f"Перестановка строк {k+1} и {max_row+1}")
        
        for p in range(k, n+1):
            numerator = aug[k][p]  # a_{k+1 p}
            denominator = aug[k][k]  # a_{k+1 k+1}
            
            sum_num = 0
            sum_den = 0
            for r in range(k):
                sum_num += aug[r][p] * aug[k][r]  # a_{r p}^{(k)} * a_{k+1 r}
                sum_den += aug[r][k] * aug[k][r]  # a_{r k+1}^{(k)} * a_{k+1 r}
            
            if p == k:
                aug[k][p] = 1.0
            else:
                aug[k][p] = (aug[k][p] - sum_num) / (aug[k][k] - sum_den)
        
        for i in range(n):
            if i != k:
                for p in range(k, n+1):
                    # Малая формула: a_{i p}^{(k+1)} = a_{i p}^{(k)} - a_{k+1 p}^{(k+1)} * a_{i k+1}^{(k)}
                    aug[i][p] = aug[i][p] - aug[k][p] * aug[i][k]
        
        print_matrix(aug)
    
    x = [aug[i][n] for i in range(n)]
    
    print("\nРешение:")
    for i in range(n):
        print(f"x{i+1} = {x[i]:.8f}")
    
    return x

def print_matrix(matrix):
    columns = [f"x{j+1}" for j in range(len(matrix[0])-1)] + ["b"]
    data = [[f"{elem:.6f}" for elem in row] for row in matrix]
    df = pd.DataFrame(data, columns=columns)
    print(df)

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
        x = gauss_elimination(A, b, n)
        print("Решение:", x)
    elif not isDetNeqZero:
        print("Матрица вырождена")
    else:
        print("Число обусловленности слишком велико: ", mu_)