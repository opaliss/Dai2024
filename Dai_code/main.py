from scipy.sparse import linalg
from hermite_functions import hermite_functions
import matplotlib.pyplot as plt

import sys  ### Sys
import numpy as np  ### Numpy
import tmm  ### Transport Matrices of the Moments models
import fdm1d as nm  ### Finite Difference Method

print("num of nodes in 1D : ", int(sys.argv[1]))
print("if we use technique: ", int(sys.argv[2]))

mNode = int(sys.argv[1])  ### num of nodes in one dimension
USE_TECH = int(sys.argv[2])  ### New technique
### if == 1: new USE_TECH
### if == 0: francis filbet method

### ********************************************************************* ###
###                                                                       ###
### INITIAL CONDITION                                                     ###
###                                                                       ###
### ********************************************************************* ###
ac = 0.01
kc = 0.50


def f0(y, L):
    inside = (np.cos(2 * kc * y) + np.cos(3 * kc * y)) / 1.2 + np.cos(kc * y)

    return 12 / 7 * (1 + ac * inside)


def f2(y, L):
    inside = (np.cos(2 * kc * y) + np.cos(3 * kc * y)) / 1.2 + np.cos(kc * y)

    return 10 / 7 * (1 + ac * inside) * np.sqrt(2)


### ********************************************************************* ###
###                                                                       ###
### PARAMETERS                                                            ###
###                                                                       ###
### ********************************************************************* ###
L = 2 * np.pi / kc  # Length of the square
Omg = 1.0  # Omega
Epsilon = 0.2  # Epsilon
N = 64  # grand N
nMnts = (N + 1)  # num of moments
numIters = 4001  # number of iterations
timeStep = 0.01  # time step
constant = np.power(np.pi, 1. / 4.)  # constant
npnts = (mNode + 1)  # number of points (periodic points exclued)
qe = +1.0  # the electron charge
T = +2.0  # temperatrue
TPrime = 0.0  # derivative of temperature
l2NormE = 0.0  # l2 norm of the E field
l2NormEP = 0.0  # l2 norm of the E field at previous step
eps = 0.00000
gamma = 0.0


### ********************************************************************* ###
###                                                                       ###
### PRINT                                                                 ###
###                                                                       ###
### ********************************************************************* ###
def hermiteNumSolutions(sol, nMnts, T, L, mNode):
    y_range = 6.
    y_points = 6.
    h_length = 0.1
    v_space = np.arange(-y_range, y_range, h_length)
    v_space /= np.sqrt(T)

    N = mNode + 1
    hx = L / (N - 1)
    x_space = hx * np.arange(0, N)

    y_num = np.zeros((v_space.size, N))
    for i in range(N):
        for j in range(nMnts):
            hf = hermite_functions(j, v_space, all_n=False)
            y_num[:, i] += hf * sol[i + j * N] / np.sqrt(T)

    for i in range(N):
        for j in range(v_space.size):
            y_num[j, i] *= np.exp(-v_space[j] ** 2 / 2)

    return y_num


def hermitePrintSolutions(y_num, nMnts, T, L, mNode, it):
    x_range = 6.
    x_points = 6.
    h_length = 0.1
    v_space = np.arange(-x_range, x_range, h_length)
    v_space /= np.sqrt(T)
    v_space_vrai = np.sqrt(T) * v_space

    N = mNode + 1
    hx = L / (N - 1)
    x_space = hx * np.arange(0, N)

    xm, ym = np.meshgrid(x_space, v_space_vrai)

    plt.figure(figsize=(18, 10))
    maxZ = np.max(y_num)
    minZ = np.min(y_num)
    cmap = plt.get_cmap('jet')
    plt.contourf(xm, ym, y_num, 500, cmap=cmap, vmin=minZ, vmax=maxZ)

    cbar = plt.colorbar()
    old_ticks = list(cbar.get_ticks())
    new_ticks = [minZ, maxZ]
    cbar.set_ticks(new_ticks)
    plt.savefig(f'plot_{it}.png')
    plt.close()


### ********************************************************************* ###
###                                                                       ###
### VARIABLES                                                             ###
###                                                                       ###
### ********************************************************************* ###
### Transport Matrices of the Moments models
IM = tmm.matrixIMaster(N)  ### I matrix in 1D velocity
AM = tmm.matrixAMaster(N)  ### A matrix in 1D velocity
DM = tmm.matrixDMaster(N)  ### D matrix in 1D velocity
RM = tmm.matrixRMaster(N)  ### R matrix in 1D velocity
GSM = tmm.matrixGramSchmidtMaster(N, T, eps)  ### Gram-Schmidt matrix in 1D velocity

if USE_TECH == False:
    rowsA1, colsA1, valsA1 = tmm.matrixExtrait(AM)  ### A1 matrix in 2D velocity
    rowsD1, colsD1, valsD1 = tmm.matrixExtrait(DM)  ### D1 matrix in 2D velocity
    rowsR1, colsR1, valsR1 = tmm.matrixExtrait(RM)  ### R1 matrix in 2D velocity
    rowsGS, colsGS, valsGS = tmm.matrixExtrait(GSM)
elif USE_TECH == True:
    ATildeM = tmm.matrixAMasterCorrection(N, AM)
    DTildeM = tmm.matrixDMasterCorrection(N, DM)

    rowsA1, colsA1, valsA1 = tmm.matrixExtrait(ATildeM)  ### A1 matrix in 2D velocity
    rowsD1, colsD1, valsD1 = tmm.matrixExtrait(DTildeM)  ### D1 matrix in 2D velocity
    rowsGS, colsGS, valsGS = tmm.matrixExtrait(GSM)

### FINITE DIFFERENCE MATRICES
### OR FINITE ELEMENT MATRICES
nzeros = npnts * nMnts
uls = np.zeros(nzeros)
vls = np.zeros(nzeros)
rhs = np.zeros(nzeros)
E1 = np.zeros(npnts)
rho = np.zeros(npnts)

matDy = nm.getMatrixDy(mNode, L)
matL = nm.getMatrixLaplacian(mNode, L)

error = nm.getFixedMat(mNode, L, 0, matL)
error = nm.setInitRHS(mNode, L, f0, 1., rhs, 0)
error = nm.setInitRHS(mNode, L, f0, 1., uls, 0)
error = nm.setInitRHS(mNode, L, f2, 1., uls, 2)

uls = uls / constant / qe


### ********************************************************************* ###
###                                                                       ###
### LINEAR OPERATOR IN GMRES                                              ###
###                                                                       ###
### ********************************************************************* ###
def mv1(v, alfa):
    vvv = v.astype(np.float64)
    tmp1 = np.zeros(len(v))

    for i in range(nMnts):
        tmp1[i * npnts: (i + 1) * npnts] = matDy.dot(v[i * npnts: (i + 1) * npnts])

    tmp1 *= -1. * timeStep * alfa * np.sqrt(T)  ### -1. means -A U

    error = tmm.transportMV(rowsA1, colsA1, valsA1, npnts, tmp1, vvv, 1.0)

    return vvv


def lmv1(v): return mv1(v, -0.5)


def rmv1(v): return mv1(v, +0.5)


def mv2(v, alfa):
    vvv = v.astype(np.float64)
    tmp1 = np.zeros(len(v))

    for i in range(nMnts):
        tmp1[i * npnts: (i + 1) * npnts] = v[i * npnts: (i + 1) * npnts] * E1 * qe

    tmp1 *= -1. * timeStep * alfa / np.sqrt(T)  ### -1. means -D U

    error = tmm.transportMV(rowsD1, colsD1, valsD1, npnts, tmp1, vvv, 1.0)

    if USE_TECH == False:
        tmp3 = v.astype(np.float64)
        tmp3 *= -1. * timeStep * alfa * TPrime / T / 2.  ### -1. means -R U

        err = tmm.transportMV(rowsR1, colsR1, valsR1, npnts, tmp3, vvv, 1.0)

    return vvv


def lmv2(v): return mv2(v, -0.5)


def rmv2(v): return mv2(v, +0.5)


scr1 = linalg.LinearOperator((nzeros, nzeros), matvec=lmv1)
scr2 = linalg.LinearOperator((nzeros, nzeros), matvec=lmv2)

### ********************************************************************* ###
###                                                                       ###
### METHOD OF CRANK NICOLSON                                              ###
###                                                                       ###
### ********************************************************************* ###
for i in range(numIters):

    ### Splitting algorithm: 1st step
    rhs = rmv1(uls)
    sol, info = linalg.gmres(scr1, rhs, restart=500, rtol=1e-9)

    ### Calculate the electric  field
    for j in range(len(rho)): rho[j] = (sol[j] * constant)
    glb_mean = np.mean(rho)
    for j in range(len(rho)): rho[j] = -(rho[j] - glb_mean)

    phi, info = linalg.gmres(matL, rho, restart=500, rtol=1e-9)

    err = nm.electricFieldE1(mNode, L, phi, E1)

    ### Splitting algorithm: 2nd step
    rhs = rmv2(sol)
    uls, info = linalg.gmres(scr2, rhs, restart=500, rtol=1e-9)

    ### Update temperature
    if USE_TECH == False:
        l2NormEP = l2NormE
        l2NormE1 = np.linalg.norm(E1, np.inf)
        l2NormE = l2NormE1
        T = tmm.getTemperature(l2NormEP, l2NormE, T, timeStep, gamma)
        TPrime = tmm.getDerivativeT(l2NormE, TPrime, gamma)
    else:
        l2NormE1 = np.linalg.norm(E1, np.inf)
        l2NormE = l2NormE1

    ### Mass and l2 norm of U
    mass = 0.
    for j in range(npnts): mass += uls[j]
    l2NormU = np.linalg.norm(uls, ord=2)

    ### V = AU
    err = tmm.transportMV(rowsGS, colsGS, valsGS, npnts, uls, vls, 0.0)
    l2NormV = np.dot(uls, vls)

    #### Open the file for writing
    with open("record_2stream.dat", "a") as file:
        now = (i + 1.0) * timeStep
        out = "%.3f <AU, U>= %e l2U= %e mass= %e T= %e dT= %e energy= %e" % (
        now, l2NormV, l2NormU, mass, T, TPrime, .5 * l2NormE ** 2)
        print(out)  # Print to the console
        file.write(out + "\n")  # Write to the file

    if i % 1000 == 0:
        y_num = hermiteNumSolutions(uls, nMnts, T, L, mNode)
        error = hermitePrintSolutions(y_num, nMnts, T, L, mNode, i)
