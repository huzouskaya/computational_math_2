import numpy as np

def rotation(A, tol=1e-12, max_iter=1000):
    """
    Метод вращений с преградами
    """
    n = A.shape[0]
    S = A.copy().astype(float)
    
    for _ in range(max_iter):
        max_val = 0.0
        i, j = 0, 1
        for p in range(n):
            for q in range(p + 1, n):
                if abs(S[p, q]) > max_val:
                    max_val = abs(S[p, q])
                    i, j = p, q
        
        if max_val < tol:
            break
        
        a_ii = A[i, i]
        a_jj = A[j, j]
        a_ij = A[i, j]
        
        # d = √[(a_ii - a_jj)^2 + 4*(a_ij)^2]
        d = np.sqrt((a_ii - a_jj)**2 + 4 * a_ij**2)
        if d == 0:
            continue
        
        # c = √{ 1/2 * [ 1 + |a_ii - a_jj| / d ] }
        c = np.sqrt(0.5 * (1 + abs(a_ii - a_jj) / d))
        # s = sign[ a_ij * (a_ii - a_jj) ] * √{ 1/2 * [ 1 - |a_ii - a_jj| / d ] }
        sign_term = np.sign(a_ij * (a_ii - a_jj)) if a_ij * (a_ii - a_jj) != 0 else 1.0
        s = sign_term * np.sqrt(0.5 * (1 - abs(a_ii - a_jj) / d))

        # a_ki^(m+1) = c * a_ki^(m) + s * a_kj^(m)
        # a_kj^(m+1) = -s * a_ki^(m) + c * a_kj^(m)
        # a_ik = a_ki, a_jk = a_kj
        for k in range(n):
            if k != i and k != j:
                S[k, i] = c * A[k, i] + s * A[k, j]
                S[i, k] = S[k, i]
                S[k, j] = -s * A[k, i] + c * A[k, j]
                S[j, k] = S[k, j]
                
        # a_ii^(m+1) = c² * a_ii^(m) - 2*c*s * a_ij^(m) + s² * a_jj^(m)
        # a_jj^(m+1) = s² * a_ii^(m) + 2*c*s * a_ij^(m) + c² * a_jj^(m)
        S[i, i] = c*c * A[i, i] - 2*c*s * A[i, j] + s*s * A[j, j]
        S[j, j] = s*s * A[i, i] + 2*c*s * A[i, j] + c*c * A[j, j]
        # a_ij^(m+1) = a_ji^(m+1) = 0
        S[i, j] = S[j, i] = 0.0
    return np.sort(np.diag(S))

A = np.array([
[1.00, 0.42, 0.54, 0.66],
[0.42, 1.00, 0.32, 0.44],
[0.54, 0.32, 1.00, 0.22],
[0.66, 0.44, 0.22, 1.00]
])

print("Исходная матрица A:\n", A)
eigenvalues = rotation(A)
print("\nСобственные значения:\n", eigenvalues)
print("Точность:", (np.prod(eigenvalues) - np.linalg.det(A)))