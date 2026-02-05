import numpy as np

def reverse(A, eps=1e-16, max_iter=1000):
    """
    Метод обратной итерации
    """
    n = A.shape[0]
    x = np.random.rand(n)
    x = x / np.max(np.abs(x))

    d_prev = 1.0

    for k in range(max_iter):
        # A x^(k) = x^(k-1)
        x_new = np.linalg.solve(A, x)  # x^(k) = A^{-1} x^(k-1)
        d_k = np.max(np.abs(x_new))
        if d_k == 0:
            break
        x_new = x_new / d_k

        if abs(1/d_k - 1/d_prev) < eps:
            x = x_new
            break

        d_prev = d_k
        x = x_new

    lambda_min = 1 / d_k
    return lambda_min, x

if __name__ == "__main__":
    n = 10
    A = np.random.randint(-100, 100, size=(n, n)) 
    for i in range(n):
        A[i, i] = sum(abs(A[i, j]) for j in range(n) if j != i) + 1

    eigenvalue, eigenvector = reverse(A)
    print("A\n", A)
    print("Максимальное собственное значение:\n", eigenvalue)
    print("Соответствующий собственный вектор:\n", eigenvector)