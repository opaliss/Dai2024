import numpy as np


def kroneckerDelta(i, j):
    # Kronecker delta function

    delta_func = 0
    if i >= 0 and j >= 0:
        delta_func = np.equal(i, j).astype(int)
    return delta_func


def matrixD(n, T):
    # The infinite matrix related to the electric field(truncated by n)

    # param  n: the dimension of the truncated matrix
    # return D: n \times n matrix (NumPy Array)
    D = np.zeros((n, n))
    for i in range(0, n):
        for j in range(0, n):
            D[i, j] = - np.sqrt(2.0 * i) / np.sqrt(T)
            D[i, j] *= kroneckerDelta(j, i - 1)
    return D


def matrixA(n, T, var=0):
    # The Gram infinite matrix (truncated by n)

    # param  n: the dimension of the truncated Gram matrix
    # return A: n \times n  matrix (NumPy Array)
    A = np.zeros((n, n))
    A[0, 0] = 1 / np.sqrt(2 * T)
    for i in range(1, n):
        A[i, i] = A[i - 1, i - 1] * (2 * i - 1) / (2 * i)

    for i in range(0, n):
        for j in range(1, i + 1):  ## changement à vérifier
            if (i - j) >= 0 and (i + j) < n:
                A[i - j, i + j] = -np.sqrt((i - (j - 1)) / (i + j)) * A[i - (j - 1), i + (j - 1)]
                A[i + j, i - j] = A[i - j, i + j]

    for i in range(0, n): A[i, i] += var

    return A


def matrixPrint(Mat):
    # Print elements of matrix A with format "%.2f"

    # param Mat: matrix
    for row in Mat:
        for element in row:
            print("{:.3f}".format(element), end=" ")
        print()

    print()


def matrixCorrection1(nMon, D, T):
    matD = np.copy(D)
    C = np.zeros(nMon)
    if (nMon % 2 == 1):
        M = int((nMon - 1) / 2)
        for k in range(M, 0, -1):
            if (k == M):
                C[2 * k - 1] = np.sqrt((2 * k + 1) * 2 * k) / (4 * (M - k + 1)) * (-1.000)
            else:
                C[2 * k - 1] = np.sqrt((2 * k + 1) * 2 * k) / (4 * (M - k + 1)) * C[2 * k + 1]

    else:
        M = int(nMon / 2)
        for k in range(M, 0, -1):
            if (k == M):
                C[2 * k - 2] = np.sqrt((2 * k - 1) * 2 * k) / (4 * (M - k + 1)) * (-1.000)
            else:
                C[2 * k - 2] = np.sqrt((2 * k - 1) * 2 * k) / (4 * (M - k + 1)) * C[2 * k + 0]

    C *= -np.sqrt(nMon * 2 / T)
    matD[:, nMon - 1] = C

    return matD