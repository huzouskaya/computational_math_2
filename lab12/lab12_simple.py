import numpy as np

def simple(A, eps=1e-16, max_iter=1000):
    """
    Метод простой итерации
    """
    n = A.shape[0]
    x = np.random.rand(n)
    x = x / np.max(np.abs(x))

    for k in range(max_iter):
        x_new = A @ x
        d_k = np.max(np.abs(x_new))
        if d_k == 0:
            break
        x_new = x_new / d_k

        if np.max(np.abs(x_new - x)) < eps:
            x = x_new
            break
        x = x_new

    lambda_max = d_k
    return lambda_max, x

if __name__ == "__main__":
    n = 10
    A = np.random.randint(-100, 100, size=(n, n)) 
    for i in range(n):
        A[i, i] = sum(abs(A[i, j]) for j in range(n) if j != i) + 1

    eigenvalue, eigenvector = simple(A)
    print("A\n", A)
    print("Максимальное собственное значение:\n", eigenvalue)
    print("Соответствующий собственный вектор:\n", eigenvector)