import numpy as np


def A_matrix_Opi(N, alpha):
    """

    :param N:
    :param alpha:
    :return:
    """
    A = np.zeros((N, N))
    A[0, 0] = alpha / np.sqrt(2 * np.pi)
    for i in range(1, N):
        A[i, i] = A[i - 1, i - 1] * (2 * i - 1) / (2 * i)

    for i in range(0, N):
        for j in range(1, i + 1):
            if (i - j) >= 0 and (i + j) < N:
                A[i - j, i + j] = -np.sqrt((i - (j - 1)) / (i + j)) * A[i - (j - 1), i + (j - 1)]
                A[i + j, i - j] = A[i - j, i + j]
    return A


def matrixGramSchmidtMaster(N, T):
    # The Gram-Schmidt infinite matrix (truncated by N)
    nIdx = N + 1

    A = np.zeros((nIdx, nIdx))
    A[0, 0] = 1. / np.sqrt(2. * T)
    for i in range(1, nIdx):
        A[i, i] = A[i - 1, i - 1] * (2 * i - 1) / (2 * i)
    for i in range(0, nIdx):
        for j in range(1, i + 1):
            if (i - j) >= 0 and (i + j) < nIdx:
                A[i - j, i + j] = -np.sqrt((i - (j - 1)) / (i + j)) * A[i - (j - 1), i + (j - 1)]
                A[i + j, i - j] = A[i - j, i + j]
    return A




def matrixAMaster(N):
    # Matrix
    nIdx = N + 1
    matA = np.zeros((nIdx, nIdx))

    for n in range(nIdx):
        m = n - 1
        if m >= 0: matA[n, m] += np.sqrt((m + 1.) / 2.)

    for n in range(nIdx):
        m = n + 1
        if m <= N: matA[n, m] += np.sqrt((m + 0.) / 2.)

    return matA

def matrixDMaster(N):
    # Matrix
    nIdx = N + 1
    matD = np.zeros((nIdx, nIdx))

    for n in range(nIdx):
        m = n - 1
        if m >= 0: matD[n, m] += -np.sqrt((n + 0.) * 2.)

    return matD

def matrixDMasterCorrection(N, DM):
    nMon = N + 1
    matD = np.copy(DM)
    C = np.zeros(nMon)
    G = np.zeros(nMon)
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

    C *= -np.sqrt(nMon * 2)
    matD[:, nMon - 1] = C

    return matD

def matrixAMasterCorrection(N, AM):
    nMon = N + 1
    matA = np.copy(AM)
    C = np.zeros(nMon)
    G = np.zeros(nMon)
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

    C *= +np.sqrt(nMon / 2.)
    matA[:, nMon - 1] += C

    return matA
