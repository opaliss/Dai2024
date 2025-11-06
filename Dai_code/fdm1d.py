import numpy as np
import matplotlib.pyplot as plt

from matplotlib.ticker import MaxNLocator
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import gmres


### Finite Difference Method
def getFixedMat(mNode, L, i, A):
    # Fix
    N = mNode + 1  # all unknowns in one dimension
    h = L / (N - 1)  # step
    dim = N  # dimension

    row = i
    # Get the indices for the first row
    row_start = A.indptr[row + 0]
    row_end = A.indptr[row + 1]

    # Traverse the elements in the first row
    for idx in range(row_start, row_end):

        A.data[idx] = 0.0

        if A.indices[idx] == row: A.data[idx] = 1.0

    return 0


def getMatrixDy(mNode, L):
    # Mat
    N = mNode + 1  # all unknowns in one dimension
    h = L / (N - 1)  # step
    dim = N  # dimension

    A = np.zeros((dim, dim))

    for i in range(N):
        # With periodic boundary conditions
        k = i
        l = 0
        m = 0

        if (i == 0):
            l = N - 1
        else:
            l = i - 1
        if (i == mNode):
            m = 0
        else:
            m = i + 1

        A[k, l] = -1.0 / (2. * h)
        A[k, m] = +1.0 / (2. * h)
    '''
    for i in range(N):
        # With periodic boundary conditions
        k = i
        l = 0
        m = 0
        n = 0
        o = 0

        if(i==0):           l = N-1
        else:               l = i-1
        if(i==mNode):       m = 0
        else:               m = i+1
        if(i==0):           n = N-2
        elif(i==1):         n = N-1
        else:               n = i-2
        if(i==mNode):       o = 1
        elif(i==(mNode-1)): o = 0
        else:               o = i+2

        A[k, l] = -8.0 / (12.*h)
        A[k, m] = +8.0 / (12.*h)
        A[k, n] = +1.0 / (12.*h)
        A[k, o] = -1.0 / (12.*h)
    '''

    return csr_matrix(A)


def getMatrixLaplacian(mNode, L):
    # Mat
    N = mNode + 1  # all unknowns in one dimension
    h = L / (N - 1)  # step
    dim = N  # dimension

    A = np.zeros((dim, dim))

    for i in range(N):
        # With periodic boundary conditions
        k = i
        l = 0
        m = 0

        if (i == 0):
            l = N - 1
        else:
            l = i - 1
        if (i == mNode):
            m = 0
        else:
            m = i + 1

        A[k, k] = (+2.0 / h ** 2)
        A[k, l] = (-1.0 / h ** 2)
        A[k, m] = (-1.0 / h ** 2)
    '''
    for i in range(N):
        # With periodic boundary conditions
        k = i
        l = 0
        m = 0
        n = 0
        o = 0

        if(i==0):           l = N-1
        else:               l = i-1
        if(i==mNode):       m = 0
        else:               m = i+1
        if(i==0):           n = N-2
        elif(i==1):         n = N-1
        else:               n = i-2
        if(i==mNode):       o = 1
        elif(i==(mNode-1)): o = 0
        else:               o = i+2

        A[k, k] =  30.0 / ( 12.*h**2 )
        A[k, o] =  +1.0 / ( 12.*h**2 )
        A[k, m] = -16.0 / ( 12.*h**2 )
        A[k, l] = -16.0 / ( 12.*h**2 )
        A[k, n] =  +1.0 / ( 12.*h**2 )
    '''

    return csr_matrix(A)


def getInitRHS(mNode, L, f, Q):
    # RHS
    N = mNode + 1  # all unknowns in one dimension
    h = L / (N - 1)  # step
    dim = N  # dimension

    rhs = np.zeros(dim)
    Y = h * np.arange(0, N)

    for i in range(N):
        y = Y[i]
        rhs[i] = f(y, L)

    gamma = 0.
    for i in range(dim): gamma += (rhs[i] * h)
    for i in range(dim): rhs[i] *= (Q / gamma)

    return 0


def setInitRHS(mNode, L, f, Q, rhs, momNumber):
    # RHS
    N = mNode + 1  # all unknowns in one dimension
    h = L / (N - 1)  # step
    dim = N  # dimension
    Y = h * np.arange(0, N)

    for i in range(N):
        y = Y[i]
        rhs[i + momNumber * N] = f(y, L)

        # gamma = 0.
    # for i in range(rhs.size): gamma  += (rhs[i]*h)
    # for i in range(rhs.size): rhs[i] *= (Q/ gamma)

    return 0


def electricFieldE1(mNode, L, sol, elec):
    # Mat
    N = mNode + 1  # all unknowns in one dimension
    h = L / (N - 1)  # step
    dim = N  # dimension

    for i in range(N):
        k = i
        l = 0
        m = 0

        if (i == 0):
            l = N - 1
        else:
            l = i - 1
        if (i == mNode):
            m = 0
        else:
            m = i + 1

        elec[k] = +(sol[m] - sol[l]) / (2. * h)
    '''
    for i in range(N):
        k = i
        l = 0
        m = 0
        n = 0
        o = 0

        if(i==0):           l = N-1
        else:               l = i-1
        if(i==mNode):       m = 0
        else:               m = i+1
        if(i==0):           n = N-2
        elif(i==1):         n = N-1
        else:               n = i-2
        if(i==mNode):       o = 1
        elif(i==(mNode-1)): o = 0
        else:               o = i+2

        elec[k] = +(-8*sol[l]+8*sol[m]+sol[n]-sol[o]) / (12.*h)
    '''

    return 0
