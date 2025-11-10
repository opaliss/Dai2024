from Dai_code.advection.print import *
from Dai_code.advection.operators import matrixA, matrixD, matrixCorrection1
from Dai_code.advection.impicit_midpoint import implicit_midpoint_solver_single_stream
import scipy as sp
import numpy as np

import matplotlib

matplotlib.use('Agg')

USE_STABILIZED = 0  # (0 == Delzanno method, 1 == Method #1, 2 ==  Method #2)

# parameters
N = 20  # number of Hermite moments
dt = 0.1  # time-stepping
Nt = int(50)  # number of time-steps
t_vec = np.linspace(0, int(Nt * dt), int(Nt) + 1)
T = 2


# construct operators
matA = matrixA(n=N, T=T)
matD = matrixD(n=N, T=T)

if USE_STABILIZED == 0:
    newD = matD
elif USE_STABILIZED == 1:
    newD = matrixCorrection1(nMon=N, D=matD, T=T)
elif USE_STABILIZED == 2:
    G1 = np.matmul(matA, matD)
    G2 = np.transpose(G1)
    G3 = 0.5 * (G1 - G2)
    G4 = sp.linalg.solve(matA, G3)
    newD = G4

# initial condition
uCN = np.zeros(N)
uCN[0] = 1.
uCN[1] = 0.

y_ini, y_ref = hermiteAnaSolutions(uCN, N, T)


def rhs(y):
    return newD @ y


y_sol = implicit_midpoint_solver_single_stream(y_0=uCN, right_hand_side=rhs, t_vec=t_vec, dt=dt,
                                               r_tol=1e-8, a_tol=1e-10)

for ii in range(Nt):

    tmp = np.dot(matA, y_sol[:, ii])
    norm2 = np.dot(y_sol[:, ii], tmp)
    norm3 = np.dot(y_sol[:, ii], y_sol[:, ii])
    if ii % 5 == 0:
        print(ii, "| norme^2= ", norm2, norm3, "| mass= ", y_sol[0, ii])
        y_num = hermiteNumSolutions(y_sol[:, ii], N, T)
        error = hermitePrintSolutions(y_ini, y_num, ii)
