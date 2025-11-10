import numpy as np
from hermite_functions import hermite_functions

import matplotlib.pyplot as plt

import matplotlib
matplotlib.use('Agg')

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
    plt.savefig(f'two_stream/plot_{it}.png')
    plt.close()

