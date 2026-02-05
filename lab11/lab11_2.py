import numpy as np

def rotation(A, p=12, max_iter=1000):
    """
    Метод вращений с преградами
    """
    n = A.shape[0]
    S = A.copy().astype(float)

    initial_max = np.max(np.abs(S[np.triu_indices(n, k=1)]))
    
    iter_count = 0
    for k in range(1, p + 1):
        V_k = initial_max * 10**(-k)


        while iter_count < max_iter:
            max_val = 0.0
            i, j = 0, 1
            for p_idx in range(n):
                for q_idx in range(p_idx + 1, n):
                    if abs(S[p_idx, q_idx]) > max_val:
                        max_val = abs(S[p_idx, q_idx])
                        i, j = p_idx, q_idx

            if max_val < V_k:
                break

            if S[i, i] == S[j, j]:
                c = np.cos(np.pi / 4)
                s = np.sin(np.pi / 4)
            else:
                theta = 0.5 * np.arctan2(2 * S[i, j], S[i, i] - S[j, j])
                c = np.cos(theta)
                s = np.sin(theta)

            T = np.eye(n)
            T[i, i] = c
            T[j, j] = c
            T[i, j] = -s
            T[j, i] = s

            S = T.T @ S @ T

            iter_count += 1
    print(iter_count)

    eigenvalues = np.diag(S)
    return np.sort(eigenvalues)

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

print("Исходная матрица A:\n", A)
eigenvalues = rotation(A)
print("\nСобственные значения:\n", eigenvalues)
print("Сравнение с numpy:", np.max(np.abs(eigenvalues - np.sort(np.linalg.eigvalsh(A)))))
print("Точность через определитель:", (np.prod(eigenvalues) - np.linalg.det(A)))