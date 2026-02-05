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
    Метод Гаусса с выбором главного элемента по всей матрице
    '''
    b_flat = b.flatten()
    aug = [A[i].copy().tolist() + [b_flat[i]] for i in range(n)]
    
    col_order = list(range(n))
    
    print("Начальная матрица:")
    print_matrix(aug)
    
    for k in range(n-1):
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
        
        for i in range(k+1, n):
            m_ik = aug[i][k] / aug[k][k]
            print(f"m_{i+1}{k+1} = {aug[i][k]:.6f} / {aug[k][k]:.6f} = {m_ik:.6f}")
            
            for j in range(k, n+1):
                aug[i][j] -= m_ik * aug[k][j]
        
        print_matrix(aug)
    
    x_temp = [0.0] * n
    for i in range(n-1, -1, -1):
        sum_ax = 0.0
        for j in range(i+1, n):
            sum_ax += aug[i][j] * x_temp[j]
        x_temp[i] = (aug[i][n] - sum_ax) / aug[i][i]
        print(f"x_{i+1} = ({aug[i][n]:.6f} - {sum_ax:.6f}) / {aug[i][i]:.6f} = {x_temp[i]:.6f}")
    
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
    n = 5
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