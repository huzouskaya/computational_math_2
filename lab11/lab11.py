import numpy as np

def rotation(A, tol=1e-12, max_iter=1000):
    """
    Метод вращений с преградами
    """
    n = A.shape[0]
    S = A.copy()
    iter_count = 0

    while iter_count < max_iter:
        converged = True
        for i in range(n - 1):
            for j in range(i + 1, n):
                if abs(S[i, j]) > tol:
                    converged = False
                    if S[i, i] == S[j, j]:
                        c = np.cos(np.pi / 4)
                        s = np.sin(np.pi / 4)
                    else:
                        theta = 0.5 * np.arctan(2 * S[i, j] / (S[i, i] - S[j, j]))
                        c = np.cos(theta)
                        s = np.sin(theta)

                    T = np.eye(n)
                    T[i, i] = c
                    T[j, j] = c
                    T[i, j] = -s
                    T[j, i] = s

                    S = T.T @ S @ T

        if converged:
            break
        iter_count += 1

    eigenvalues = np.diag(S)
    return np.sort(eigenvalues)

# n = 10
# M = np.random.randint(-10, 10, size=(n, n))
# A = M.T @ M + np.eye(n) * n

# A = np.array([
# [-0.168700,  0.353699,  0.008540,  0.733624],
# [ 0.353699,  0.056519, -0.723182, -0.076440],
# [ 0.008540, -0.723182,  0.015938,  0.342333],
# [ 0.733624, -0.076440,  0.342333, -0.045744]
# ])

A = np.array([
[2.2, 1.0, 0.5, 2.0],
[1.0, 1.3, 2.0, 1.0],
[0.5, 2.0, 0.5, 1.6],
[2.0, 1.0, 1.6, 2.0]
])

# A = np.array([
# [1.00, 0.42, 0.54, 0.66],
# [0.42, 1.00, 0.32, 0.44],
# [0.54, 0.32, 1.00, 0.22],
# [0.66, 0.44, 0.22, 1.00]
# ])

print("A:\n", A)
eigenvalues = rotation(A)
print("Собственные значения:\n", eigenvalues)
print("det через собственные значения:", np.prod(eigenvalues))
print("det напрямую:", np.linalg.det(A))