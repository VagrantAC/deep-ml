import numpy as np

def min_norm_solution(A, b):
    M = A @ A.T
    y = np.linalg.solve(M, b)
    x_hat = A.T @ y
    return x_hat

def min_norm_via_kkt(A, b):
    m, n = A.shape
    
    KKT = np.zeros((n + m, n + m))
    KKT[:n, :n] = 2 * np.eye(n)
    KKT[:n, n:] = A.T
    KKT[n:, :n] = A

    rhs = np.concatenate([np.zeros(n), b])
    sol = np.linalg.solve(KKT, rhs)
    x = sol[:n]
    lam = sol[n:]
    return x, lam

def min_norm_from_particular(A, x_p):
    b = A @ x_p
    return min_norm_solution(A, b)