import numpy as np

def power_method(A, max_iter=1000, eps=1e-12):
    n = A.shape[0]
    x = np.random.rand(n)
    x = x / np.max(np.abs(x))

    lambda_old = 0.0

    for k in range(max_iter):
        x_new = A @ x
        alpha = np.max(np.abs(x_new))
        
        if alpha == 0:
            return 0.0, x_new
        
        idx = np.argmax(np.abs(x_new))
        lambda_est = x_new[idx] / x[idx]

        x = x_new / alpha

        if np.abs(lambda_est - lambda_old) < eps:
            break
        lambda_old = lambda_est

    return lambda_est, x

A = np.array([
[-10.168700,  0.353699,  0.008540,  0.733624],
[ 0.353699,  0.056519, -0.723182, -0.076440],
[ 0.008540, -0.723182,  0.015938,  0.342333],
[ 0.733, -0.076440,  0.342333, -0.045744]
])

eigenvalue, eigenvector = power_method(A)
print("A =\n", A)
print("\n собственное значение:", eigenvalue)
residual = np.linalg.norm(A @ eigenvector - eigenvalue * eigenvector, ord=np.inf)
print("Точность (остаток):", residual)

eigvals = np.linalg.eigvals(A)
print("\nСобственные значения (numpy):", eigvals)
print("Максимум по модулю:", eigvals[np.argmax(np.abs(eigvals))])