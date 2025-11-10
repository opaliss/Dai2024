from hermite_functions_advection import hermite_functions
import numpy as np
import matplotlib.pyplot as plt

import matplotlib

matplotlib.use('Agg')
###############################################
###                                         ###
### Comparison of ana and num solutions     ###
###                                         ###
###############################################

def hermiteAnaSolutions(uCN, nMon, T):
    x_range = 20.
    x_points = 20
    h_length = 0.1
    v_space = np.arange(-x_range, x_range, h_length)
    v_space /= np.sqrt(T)

    y_ini = np.zeros(v_space.size)
    y_ref = np.zeros(v_space.size)
    for i in range(nMon):
        hf = hermite_functions(i, v_space, all_n=False)
        y_ini += hf * uCN[i] / np.sqrt(T)

    for j in range(v_space.size):
        y_ini[j] *= np.exp(-v_space[j] ** 2 / 2)
        y_ref[j] = 1 / (T ** 0.5 * np.pi ** 0.25) * np.exp(-v_space[j] ** 2)

    return y_ini, y_ref


def hermiteNumSolutions(uCN, nMon, T):
    x_range = 20.
    x_points = 20
    h_length = 0.1
    v_space = np.arange(-x_range, x_range, h_length)
    v_space /= np.sqrt(T)

    y_num = np.zeros(v_space.size)
    for j in range(nMon):
        hf = hermite_functions(j, v_space, all_n=False)
        y_num += hf * uCN[j] / np.sqrt(T)

    for j in range(v_space.size):
        y_num[j] *= np.exp(-v_space[j] ** 2 / 2)

    return y_num


def hermitePrintSolutions(y_ref, y_num, ii):
    x_range = 20.
    h_length = 0.1
    v_space = np.arange(-x_range, x_range, h_length)
    plt.rcParams['font.size'] = 12
    plt.figure(1)
    plt.figure(1).set_figheight(8)
    plt.figure(1).set_figwidth(8)
    plt.plot(v_space, y_ref, '-', color='red', label='init', linewidth=4)
    plt.plot(v_space, y_num, '-', color='blue', label='solution', linewidth=4)
    plt.xlim([-12., 12.])
    plt.ylim([-1.2, 1.2])
    plt.legend(loc='upper right')
    plt.title(f'Solution at {ii}$\\Delta t$')
    plt.xlabel('v')
    plt.ylabel('f')

    # plt.show()
    plt.grid()
    plt.savefig(f'plot_{ii}.png', bbox_inches='tight')
    plt.close()

