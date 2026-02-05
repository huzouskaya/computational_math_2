import numpy as np
import pandas as pd

def bordering_inv(A, n):
    """
    Обращение матрицы методом окаймления
    """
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
        
        # α_k = a_kk - v_k * A_{k-1}^{-1} * u_k
        alpha_k = a_kk - v_k @ beta
        
        # A_k^{-1} = [[P_{k-1}, r_k], [q_k, 1/α_k]]
        new_inv = np.zeros((k+1, k+1))
        
        # P_{k-1} = A_{k-1}^{-1} + (β * γ) / α_k
        for i in range(k):
            for j in range(k):
                new_inv[i, j] = A_inv[i, j] + (beta[i] * gamma[j]) / alpha_k
        
        # r_k = -β / α_k
        for i in range(k):
            new_inv[i, k] = -beta[i] / alpha_k
        
        # q_k = -γ / α_k
        for j in range(k):
            new_inv[k, j] = -gamma[j] / alpha_k
        
        # d_kk = 1 / α_k
        new_inv[k, k] = 1.0 / alpha_k
        
        A_inv = new_inv
    
    return A_inv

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
    b = np.random.randint(-10, 10, size=n)
    
    A_inv = bordering_inv(A, n)
    x = A_inv @ b
    
    print_matrix("A", A)
    print_vector("b", b)
    print_matrix("A^{-1}", A_inv)
    print_vector("x", x.reshape(-1, 1))
    
    print(f"\nПроверки:")
    print(f"max|A * A^{-1} - I|: {np.max(np.abs(A @ A_inv - np.eye(n))):.2e}")
    print(f"max|A * x - b|:     {np.max(np.abs(A @ x - b.flatten())):.2e}")