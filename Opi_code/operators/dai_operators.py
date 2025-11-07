import numpy as np


def A_matrix_Opi(n, alpha, var=1e-12):
    """

    :param n:
    :param alpha:
    :param var:
    :return:
    """
    A = np.zeros((n, n))
    A[0, 0] = alpha / np.sqrt(2 * np.pi)
    for i in range(1, n):
        A[i, i] = A[i - 1, i - 1] * (2 * i - 1) / (2 * i)

    for i in range(0, n):
        for j in range(1, i + 1):
            if (i - j) >= 0 and (i + j) < n:
                A[i - j, i + j] = -np.sqrt((i - (j - 1)) / (i + j)) * A[i - (j - 1), i + (j - 1)]
                A[i + j, i - j] = A[i - j, i + j]

    for i in range(0, n):
        A[i, i] += var
    return A



