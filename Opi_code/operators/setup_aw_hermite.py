"""module to setup Hermite simulation.

Author: Opal Issan (oissan@ucsd.edu)
Last Update: June 6th, 2025
"""
import os
import sys
sys.path.append(os.path.abspath(os.path.join('..')))

import numpy as np
from operators.aw_hermite_operators import A1_hermite, B_small, A1_small_hermite
from operators.universal_functions import get_D_inv, A2, A3
from operators.dai_operators import A_matrix_Opi, matrixDMasterCorrection, matrixAMasterCorrection, matrixDMaster, matrixAMaster
import scipy
from operators.finite_difference import ddx_central


class SimulationSetupHermite:
    def __init__(self, Nx, Nv, epsilon, alpha_e, alpha_i, u_e, u_i, L, dt, T0, T, nu, epsilon_noise=1e-10,
                 m_e=1, m_i=1836, q_e=-1, q_i=1, problem_dir=None, u_tol=np.inf, alpha_tol=np.inf,
                 dai_modification=True):
        # set up configuration parameters
        # spatial resolution
        self.Nx = Nx
        # velocity resolution
        self.Nv = Nv
        # total number of DOF for each species
        self.N = self.Nx * self.Nv
        # parameters tolerances
        self.u_tol = u_tol
        self.alpha_tol = alpha_tol
        # epsilon displacement in initial electron distribution
        self.epsilon = epsilon
        # in the adaptive setting alpha and u are vectors and are tracked in time.
        # velocity scaling parameter (mean thermal velocity)
        self.alpha_e = alpha_e
        self.alpha_i = alpha_i
        # velocity shifting parameter (mean fluid velocity)
        self.u_e = u_e
        self.u_i = u_i
        # x grid is from 0 to L
        self.L = L
        self.dx = self.L / self.Nx
        # time stepping delta t
        self.dt = dt
        # final time
        self.T = T
        # initial start
        self.T0 = T0
        # vector of timestamps
        self.t_vec = np.linspace(self.T0, self.T, int((self.T - self.T0) / self.dt) + 1)
        # mass normalized
        self.m_e = m_e
        self.m_i = m_i
        # charge normalized
        self.q_e = q_e
        self.q_i = q_i
        # artificial collisional frequency
        self.nu = nu
        # directory name
        self.problem_dir = problem_dir
        self.dai_modification = dai_modification
        self.epsilon_noise = epsilon_noise

        # matrices
        # finite difference derivative matrix
        self.D = ddx_central(Nx=self.Nx+1, dx=self.dx, periodic=True, order=2)
        self.D_inv = get_D_inv(Nx=self.Nx, D=self.D)

        # matrix of coefficients (advection)
        # if not self.dai_modification:
        self.A_diag = A2(D=self.D, Nv=self.Nv)
        self.A_off = A1_hermite(D=self.D, Nv=self.Nv)
        self.A_col = A3(Nx=self.Nx, Nv=self.Nv)
        self.L_mat = self.alpha_e * self.A_off + self.u_e * self.A_diag + self.nu * self.A_col
        self.N_small = B_small(Nv=self.Nv)

        if self.dai_modification:
            # TODO: WARNING: WE DO NOT HAVE COLLISIONS IMPLEMENTED or u !
            # TODO: Opal's version
            # gram matrix
            A_full = A_matrix_Opi(N=self.Nv+1, alpha=self.alpha_e)
            A11 = A_full[:self.Nv, :self.Nv]
            A12 = A_full[:self.Nv, self.Nv:]
            # linear matrix
            L_full = A1_small_hermite(Nv=self.Nv+1)
            D11 = L_full[:self.Nv, :self.Nv]
            D21 = L_full[self.Nv:, :self.Nv]
            L_modified = D11 + np.linalg.solve(a=A11, b=A12 @ D21)
            # save the modified version
            self.L_modified = scipy.sparse.kron(L_modified, self.D)
            # nonlinear matrix
            N_full = B_small(Nv=self.Nv + 1).toarray()
            D11 = N_full[:self.Nv, :self.Nv]
            D21 = N_full[self.Nv:, :self.Nv]
            # save the modified version
            self.N_modified = D11 + np.linalg.solve(a=A11, b=A12 @ D21)

            # TODO: Dai's version
            L_dai = matrixAMaster(N=self.Nv-1)
            N_dai = matrixDMaster(N=self.Nv-1)
            L_modified_dai = matrixAMasterCorrection(N=self.Nv-1, AM=L_dai)
            N_modified_dai = matrixDMasterCorrection(N=self.Nv-1, DM=N_dai)
            self.L_modified_dai = scipy.sparse.kron(-L_modified_dai, self.D)
            self.N_modified_dai = -N_modified_dai
            print("hiiii")

