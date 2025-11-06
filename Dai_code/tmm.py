import numpy as np


def kroneckerDelta(i, j):
    # Kronecker delta function

    delta_func = 0
    if i >= 0 and j >= 0:
        delta_func = np.equal(i, j).astype(int)

    return delta_func


def kroneckerProduct(A, B):
    rows = np.empty(0, dtype=int)
    cols = np.empty(0, dtype=int)
    vals = np.empty(0, dtype=float)

    m, n = A.shape
    p, q = B.shape

    tmpM = np.zeros((p, q))
    for i in range(m):
        for j in range(n):
            shape = tmpM.shape
            tmpM = np.zeros(shape, dtype=tmpM.dtype)
            for k in range(p):
                for l in range(q):
                    tmpM[k][l] += A[i][j] * B[k][l]
            for k in range(p):
                for l in range(q):
                    if (tmpM[k][l] != 0):
                        row = i * p + k
                        col = j * q + l
                        val = tmpM[k][l]
                        rows = np.append(rows, row)
                        cols = np.append(cols, col)
                        vals = np.append(vals, val)

    return rows, cols, vals


def kroneckerPrinter(N, rows, cols, vals):
    # Print elements of matrix A with format "%.4f"
    nMnts = (N + 1) * (N + 1)
    A = np.zeros((nMnts, nMnts))
    for i in range(len(vals)):
        row = rows[i]
        col = cols[i]
        val = vals[i]

        A[row, col] = val

    # param A: matrix
    for row in A:
        for element in row:
            print("{:.4f}".format(element), end=" ")
        print()


def matrixExtrait(A):
    rowsA = np.empty(0, dtype=int)
    colsA = np.empty(0, dtype=int)
    valsA = np.empty(0, dtype=float)

    row, col = A.shape

    for k in range(row):
        for l in range(col):
            if (A[k][l] != 0):
                rowsA = np.append(rowsA, k)
                colsA = np.append(colsA, l)
                valsA = np.append(valsA, A[k][l])

    return rowsA, colsA, valsA


def matrixPrinter(A):
    # Print elements of matrix A with format "%.4f"

    # param A: matrix
    for row in A:
        for element in row:
            print("{:.4f}".format(element), end=" ")
        print()


def matrixIMaster(N):
    # Matrix
    nIdx = N + 1
    matI = np.zeros((nIdx, nIdx))

    for n in range(nIdx): matI[n, n] = 1.0

    return matI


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


def matrixC11Master(N):
    # Matrix
    nIdx = N + 1
    matC1 = np.zeros((nIdx, nIdx))

    for n in range(nIdx):
        m = n - 1
        if m >= 0: matC1[n, m] += np.sqrt((n + 0.) / 2.)

    return matC1


def matrixC12Master(N):
    # Matrix
    nIdx = N + 1
    matC1 = np.zeros((nIdx, nIdx))

    for n in range(nIdx):
        m = n + 1
        if m <= N: matC1[n, m] -= np.sqrt((n + 1.) / 2.)

    return matC1


def matrixC2Master(N):
    # Matrix
    nIdx = N + 1
    matC2 = np.zeros((nIdx, nIdx))

    for n in range(nIdx):
        m = n - 1
        if m >= 0: matC2[n, m] += np.sqrt((n + 0.) / 2.)

    for n in range(nIdx):
        m = n + 1
        if m <= N: matC2[n, m] += np.sqrt((n + 1.) / 2.)

    return matC2


def matrixDMaster(N):
    # Matrix
    nIdx = N + 1
    matD = np.zeros((nIdx, nIdx))

    for n in range(nIdx):
        m = n - 1
        if m >= 0: matD[n, m] += -np.sqrt((n + 0.) * 2.)

    return matD


def matrixRMaster(N):
    # Matrix
    nIdx = N + 1
    matR = np.zeros((nIdx, nIdx))

    for n in range(nIdx):
        m = n - 2
        if m >= 0: matR[n, m] += +1. * np.sqrt((m + 1.) * (m + 2.))

        matR[n, n] += (n + 0.)

    return matR


def matrixGramSchmidtMaster(N, T, eps):
    # The Gramm-Schmidt infinite matrix (truncated by N)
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
    for i in range(0, nIdx):  A[i, i] += eps

    return A


def matrixCrrctMaster(N, GS, D, alfa):
    GSD = np.matmul(GS, D)
    GSDT = np.transpose(GSD)
    Crrct = 0.5 * (GSD + alfa * GSDT)

    return Crrct


def matrixTildeMaster(N, GS, Crrct):
    TD = np.linalg.solve(GS, Crrct)

    return TD


def transportMV(rows, cols, vals, n, x, y, alfa):
    y *= alfa

    for i in range(len(vals)):
        row = rows[i]
        col = cols[i]
        val = vals[i]

        y[row * n: (row + 1) * n] += x[col * n: (col + 1) * n] * val

    return 0


def getTemperature(l2NormPrevious, l2Norm, T, tS, gamma):
    value = T + 2. * gamma * (l2NormPrevious + l2Norm) * 0.5 * tS

    return value


def getDerivativeT(l2Norm, TPrime, gamma):
    return 2. * gamma * l2Norm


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


def matrixCMasterCorrection(N, CM):
    nMon = N + 1
    matC = np.copy(CM)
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

    C *= +np.sqrt((nMon + 0.) / 2.)
    matC[:, nMon - 1] = C

    return matC
