"""Module to run Hermite two-stream instability testcase

Author: Opal Issan
Date: Nov 7th, 2025
"""
import sys, os

sys.path.append(os.path.abspath(os.path.join('../..')))

from operators.aw_hermite.aw_hermite_operators import nonlinear_aw_hermite, charge_density_aw_hermite
from operators.aw_hermite.setup_aw_hermite import SimulationSetupHermite
from operators.implicit_midpoint_single_stream import implicit_midpoint_solver_single_stream
from operators.poisson_solver import gmres_solver
import scipy
import time
import numpy as np


def rhs(y):
    # charge density computed
    rho = charge_density_aw_hermite(alpha_e=setup.alpha_e[-1],
                                    alpha_i=setup.alpha_i[-1],
                                    q_e=setup.q_e, q_i=setup.q_i,
                                    C0_e=y[:setup.Nx], C0_i=np.ones(setup.Nx) / setup.alpha_i[-1])

    # electric field computed (poisson solver)
    E = gmres_solver(rhs=rho, D=setup.D, D_inv=setup.D_inv, a_tol=1e-12, r_tol=1e-12)
    # linear operator
    D_e = setup.alpha_e[-1] * setup.A_off + setup.u_e[-1] * setup.A_diag + setup.nu * setup.A_col
    # nonlinear operator
    B_e = scipy.sparse.kron(setup.q_e * setup.B_small / setup.alpha_e[-1], scipy.sparse.diags(E))
    # evolving only electrons
    return (D_e + B_e) @ y


if __name__ == "__main__":
    setup = SimulationSetupHermite(Nx=71,
                                   Nv=100,
                                   epsilon=1e-2,
                                   alpha_e=np.sqrt(2),
                                   alpha_i=np.sqrt(2 / 1836),
                                   u_e=0,
                                   u_i=0,
                                   L=2 * np.pi/0.5,
                                   dt=1e-2,
                                   T0=0,
                                   T=30,
                                   nu=0)

    # initial condition: read in result from previous simulation
    y0 = np.zeros(setup.Nv * setup.Nx)
    # first electron 1 species (perturbed)
    x_ = np.linspace(0, setup.L, setup.Nx, endpoint=False)
    k = 0.5

    y0[:setup.Nx] = (1 + setup.epsilon*np.cos(k*x_)) / setup.alpha_e[-1]
    y0[2*setup.Nx: 3*setup.Nx] = (1 + setup.epsilon*np.cos(k*x_))

    # start timer
    start_time_cpu = time.process_time()
    start_time_wall = time.time()

    # integrate (implicit midpoint)
    sol_midpoint_u = implicit_midpoint_solver_single_stream(y_0=y0,
                                                            right_hand_side=rhs,
                                                            a_tol=1e-11,
                                                            r_tol=1e-11,
                                                            max_iter=100,
                                                            param=setup)

    end_time_cpu = time.process_time() - start_time_cpu
    end_time_wall = time.time() - start_time_wall

    print("runtime cpu = ", end_time_cpu)
    print("runtime wall = ", end_time_wall)

    # save the runtime
    np.save("../../data/aw_hermite/two_stream/sol_runtime_Nv_" + str(setup.Nv) + "_Nx_" + str(setup.Nx)
            + "_" + str(setup.T0) + "_" + str(setup.T), np.array([end_time_cpu, end_time_wall]))

    # save results
    np.save("../../data/aw_hermite/two_stream/sol_u_Nv_" + str(setup.Nv) + "_Nx_" + str(setup.Nx) + "_"
            + str(setup.T0) + "_" + str(setup.T), sol_midpoint_u)

    np.save("../../data/aw_hermite/two_stream/sol_t_Nv_" + str(setup.Nv) + "_Nx_" + str(setup.Nx)
            + "_" + str(setup.T0) + "_" + str(setup.T), setup.t_vec)
