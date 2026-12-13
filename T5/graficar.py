import scipy.io
import numpy as np
import cv2
import matplotlib.pyplot as plt


def visualizar_vert(vol, vertices, tol=1):

    proyeccion = vol.std(axis=2)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(proyeccion.T, cmap='gray', origin='lower',
              vmax=np.percentile(proyeccion, 99.5)) 

    for k, (x0, y0, z0) in enumerate(vertices, 1):
        print(f'vertice {k}: x0 = {x0}, y0 = {y0}, z0 = {z0}')
        ax.plot(x0, y0, 'r+', markersize=12, markeredgewidth=2)
        ax.text(x0 + 2, y0 + 2, f'V{k} (z={z0})', color='yellow', fontsize=11)

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    plt.show()
    
    
