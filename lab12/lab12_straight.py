import numpy as np

def straight(A, max_iter=1000, eps=1e-16):
    """
    Прямая итерация
    """
    n = A.shape[0]
    x = np.random.rand(n)
    x = x / np.linalg.norm(x)

    for _ in range(max_iter):
        x_new = A @ x
        alpha = np.max(np.abs(x_new))
        if alpha == 0:
            break
        x_new = x_new / alpha

        if np.linalg.norm(x - x_new) < eps:
            x = x_new
            break
        x = x_new

    lambda_max = x @ (A @ x)
    return lambda_max, x

if __name__ == "__main__":
    n = 20
    A = np.random.randint(-100, 100, size=(n, n)) 
    for i in range(n):
        A[i, i] = sum(abs(A[i, j]) for j in range(n) if j != i) + 1

    # A = np.array([[2, 1], [1, 2]])
    eigenvalue, eigenvector = straight(A)
    print("A\n", A)
    print("Максимальное собственное значение:\n", eigenvalue)
    print("Соответствующий собственный вектор:\n", eigenvector)
    print("np", max(abs(np.linalg.eigvals(A))))