from scipy.sparse import linalg
from plotting import hermiteNumSolutions, hermitePrintSolutions
import sys
import os
sys.path.append(os.path.abspath(os.path.join('..')))

from Opi_code.operators.poisson_solver import gmres_solver
from Opi_code.operators.finite_difference import ddx_central
from Opi_code.operators.aw_hermite_operators import charge_density_aw_hermite
from Opi_code.operators.universal_functions import get_D_inv
import numpy as np
import tmm  # transport matrices of the moments models
import fdm1d as nm  # finite difference method

# print("num of nodes in 1D : ", int(sys.argv[1]))
# print("if we use technique: ", int(sys.argv[2]))

mNode = 100  #int(sys.argv[1])  ### num of nodes in one dimension
USE_TECH = 1  #int(sys.argv[2])  ### New technique
### if == 1: new USE_TECH
### if == 0: francis filbet method

# *********************************************************************
# INITIAL CONDITION
# *********************************************************************
ac = 0.01
kc = 0.5


def f0(y):
    inside = np.cos(kc * y) # (np.cos(2 * kc * y) + np.cos(3 * kc * y)) / 1.2 +

    return (1 + ac * inside) / np.sqrt(2)


def f2(y):
    inside = np.cos(kc * y) #  (np.cos(2 * kc * y) + np.cos(3 * kc * y)) / 1.2 +

    return (1 + ac * inside)

# *********************************************************************
# PARAMETERS
# *********************************************************************
L = 2 * np.pi / kc # length of the square
Omg = 1.0  # omega
#Epsilon = 0.2  # epsilon
N = 65 # grand N
nMnts = (N + 1)  # num of moments
numIters = 4001  # number of iterations
timeStep = 0.01  # time step
constant = np.power(np.pi, 1. / 4.)  # constant
npnts = (mNode + 1)  # number of points (periodic points exclued)
qe = +1.0  # the electron charge
T = +2.0  # temperature
TPrime = 0.0  # derivative of temperature
l2NormE = 0.0  # l2 norm of the E field
l2NormEP = 0.0  # l2 norm of the E field at previous step
eps = 0.00000
gamma = 0.0


### ********************************************************************* ###
###                                                                       ###
### VARIABLES                                                             ###
###                                                                       ###
### ********************************************************************* ###
### Transport Matrices of the Moments models
IM = tmm.matrixIMaster(N)  # identity ### I matrix in 1D velocity
AM = tmm.matrixAMaster(N)  # advection ### A matrix in 1D velocity
DM = tmm.matrixDMaster(N)  # acceleration ### D matrix in 1D velocity
GSM = tmm.matrixGramSchmidtMaster(N, T, eps)   ### Gram-Schmidt matrix

if USE_TECH == False:
    rowsA1, colsA1, valsA1 = tmm.matrixExtrait(AM)  ### A1 matrix in 2D velocity
    rowsD1, colsD1, valsD1 = tmm.matrixExtrait(DM)  ### D1 matrix in 2D velocity

elif USE_TECH == True:
    ATildeM = tmm.matrixAMasterCorrection(N, AM)
    DTildeM = tmm.matrixDMasterCorrection(N, DM)

    rowsA1, colsA1, valsA1 = tmm.matrixExtrait(ATildeM)  ### A1 matrix in 2D velocity
    rowsD1, colsD1, valsD1 = tmm.matrixExtrait(DTildeM)  ### D1 matrix in 2D velocity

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

nm.getFixedMat(mNode, L, 0, matL)
nm.setInitRHS(mNode, L, f0, uls, 0)
nm.setInitRHS(mNode, L, f2, uls, 2)

uls = uls / constant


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

    error = tmm.transportMV(rows=rowsA1, cols=colsA1, vals=valsA1, n=npnts, x=tmp1, y=vvv, alfa=1.0)

    return vvv


def lmv1(v): return mv1(v, -0.5)


def rmv1(v): return mv1(v, +0.5)


def mv2(v, alfa):
    vvv = v.astype(np.float64)
    tmp1 = np.zeros(len(v))

    for i in range(nMnts):
        tmp1[i * npnts: (i + 1) * npnts] = v[i * npnts: (i + 1) * npnts] * E1 * qe

    tmp1 *= -1. * timeStep * alfa / np.sqrt(T)  ### -1. means -D U

    tmm.transportMV(rowsD1, colsD1, valsD1, npnts, tmp1, vvv, 1.0)

    return vvv


def lmv2(v): return mv2(v, -0.5)


def rmv2(v): return mv2(v, +0.5)


scr1 = linalg.LinearOperator(shape=(nzeros, nzeros), matvec=lmv1)
scr2 = linalg.LinearOperator(shape=(nzeros, nzeros), matvec=lmv2)

### ********************************************************************* ###
###                                                                       ###
### METHOD OF CRANK NICOLSON                                              ###
###                                                                       ###
### ********************************************************************* ###
for i in range(numIters):
    print("t index = " + str(i) + "/" + str(numIters))

    ### Splitting algorithm: 1st step
    # linear RHS
    rhs = rmv1(uls)
    sol, info = linalg.gmres(scr1, rhs, restart=500, rtol=1e-9)

    ### Calculate the electric  field
    for j in range(len(rho)): rho[j] = (sol[j] * constant)
    glb_mean = np.mean(rho)
    for j in range(len(rho)): rho[j] = -(rho[j] - glb_mean)

    phi, info = linalg.gmres(matL, rho, restart=500, rtol=1e-9)
    nm.electricFieldE1(mNode, L, phi, E1)

    # rho_ = charge_density_aw_hermite(alpha_e=np.sqrt(2),
    #                                 alpha_i=1,
    #                                 q_e=-1,
    #                                 q_i=1,
    #                                 C0_e=sol[:npnts] * np.sqrt(np.sqrt(np.pi)),
    #                                 C0_i=np.ones(npnts))
    #
    # # electric field computed (poisson solver)
    # D = ddx_central(Nx=npnts+1, dx=L/mNode, periodic=True, order=2)
    # D_inv = get_D_inv(Nx=npnts, D=D)
    #
    # E1_ = gmres_solver(rhs=rho, D=D, D_inv=D_inv, a_tol=1e-12, r_tol=1e-12)
    # print(E1 - E1_)

    ### Splitting algorithm: 2nd step
    # nonlinear RHS
    rhs = rmv2(sol)
    uls, info = linalg.gmres(scr2, rhs, restart=500, rtol=1e-9)

    print(uls.T @ np.kron(GSM, np.eye(npnts)) @ uls)

    if i % 1000 == 0:
        y_num = hermiteNumSolutions(uls, nMnts, T, L, mNode)
        error = hermitePrintSolutions(y_num, nMnts, T, L, mNode, i)
