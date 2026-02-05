import numpy as np
import pandas as pd

def bordering_inv(A, n):
    # A_1^{-1} = 1/a_{1,1}
    A_inv = np.array([[1.0 / A[0, 0]]])
    
    for k in range(1, n):
        # A_k = [[A_{k-1}, u_k], [v_k, a_kk]]
        u_k = A[:k, k]      # u_k = (a_{1k}, ..., a_{k-1,k})
        v_k = A[k, :k]      # v_k = (a_{k1}, ..., a_{k,k-1})
        a_kk = A[k, k]      # a_{kk}
        
        # β = A_{k-1}^{-1} * u_k
        beta = A_inv @ u_k
        
        # γ = v_k * A_{k-1}^{-1}
        gamma = v_k @ A_inv
        
        # α_k = a_kk - v_k * A_{k-1}^{-1} * u_k = a_kk - v_k @ beta
        alpha_k = a_kk - v_k @ beta
        
        # A_k^{-1} по формуле (7)
        new_inv = np.zeros((k+1, k+1))
        
        # Верхний левый блок: A_{k-1}^{-1} + (βγ)/α_k
        new_inv[:k, :k] = A_inv + np.outer(beta, gamma) / alpha_k
        
        # Правый столбец: -β/α_k
        new_inv[:k, k] = -beta / alpha_k
        
        # Нижняя строка: -γ/α_k
        new_inv[k, :k] = -gamma / alpha_k
        
        # Нижний правый элемент: 1/α_k
        new_inv[k, k] = 1.0 / alpha_k
        
        A_inv = new_inv
    
    return A_inv

def solve(A, b, n):
    """
    X_n = [X_{n-1}, 0] + (f_n - v_n*X_{n-1})/(a_nn + v_n*Q_{n-1}) * [Q_{n-1}, 1]
    где Q_{n-1} = -A_{n-1}^{-1} * u_n
    """
    if len(b.shape) > 1:
        b = b.flatten()
    
    # X_1 = b_1 / a_11
    X = np.array([b[0] / A[0, 0]])
    
    if n == 1:
        return X
    
    # Q_1 = -A_1^{-1} * u_2 = -a_12 / a_11
    Q = np.array([-A[0, 1] / A[0, 0]])
    
    A_inv_prev = np.array([[1.0 / A[0, 0]]])
    
    for k in range(2, n+1):
        u_k = A[:k-1, k-1]  # u_k = (a_{1k}, ..., a_{k-1,k})
        v_k = A[k-1, :k-1]  # v_k = (a_{k1}, ..., a_{k,k-1})
        a_kk = A[k-1, k-1]  # a_kk
        f_k = b[k-1]        # f_k
        
        numerator = f_k - v_k @ X
        denominator = a_kk + v_k @ Q  # a_kk + v_k * Q_{k-1}
        
        if abs(denominator) < 1e-12:
            raise ValueError(f"Деление на ноль на шаге k={k}, знаменатель={denominator}")
        
        lambda_k = numerator / denominator
        
        X_new = np.zeros(k)
        X_new[:k-1] = X + lambda_k * Q
        X_new[k-1] = lambda_k
        
        X = X_new
        
        if k < n:
            u_next = A[:k, k]
            beta_prev = A_inv_prev @ u_k
            gamma_prev = v_k @ A_inv_prev
            alpha_prev = a_kk - v_k @ beta_prev
            
            A_inv_new = np.zeros((k, k))
            A_inv_new[:k-1, :k-1] = A_inv_prev + np.outer(beta_prev, gamma_prev) / alpha_prev
            A_inv_new[:k-1, k-1] = -beta_prev / alpha_prev
            A_inv_new[k-1, :k-1] = -gamma_prev / alpha_prev
            A_inv_new[k-1, k-1] = 1.0 / alpha_prev
            
            A_inv_prev = A_inv_new
            
            # Q_k = -A_k^{-1} * u_{k+1}
            Q_new = -A_inv_prev @ u_next
            Q = Q_new
    
    return X

def print_matrix(title, matrix):
    df = pd.DataFrame(matrix)
    print(f"\n{title}:")
    print(df.round(6))

def print_vector(title, vector):
    df = pd.DataFrame(vector.reshape(-1, 1), columns=[''])
    print(f"\n{title}:")
    print(df.round(6))

if __name__ == "__main__":
    n = 50
    A = np.random.randint(-10, 10, size=(n, n))
    b = np.random.randint(-10, 10, size=n)
    
    print_matrix("Матрица A", A)
    print_vector("Вектор b", b)
    
    A_inv = bordering_inv(A, n)
    print_matrix("Обратная матрица A^{-1}", A_inv)
    
    I_calc = A @ A_inv
    error_inv = np.max(np.abs(I_calc - np.eye(n)))
    print(f"\nПроверка обратной матрицы:")
    print(f"|A * A^{-1} - I| = {error_inv:.2e}")
    
    x_inv = A_inv @ b
    print_vector("\nРешение x = A^{-1} * b", x_inv)
    x_solve = solve(A, b, n)
    print_vector("Решение", x_solve)
    
    print(f"\nПроверки решений:")
    print(f"|A * x_inv - b| = {np.max(np.abs(A @ x_inv - b)):.2e}")
    print(f"|A * x_solve - b| = {np.max(np.abs(A @ x_solve - b)):.2e}")
    
    print(f"|x_inv - x_solve| = {np.max(np.abs(x_inv - x_solve)):.2e}")