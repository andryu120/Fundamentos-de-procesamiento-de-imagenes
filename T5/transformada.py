import scipy.io as io
import numpy as np
import cv2
import matplotlib.pyplot as plt
from borde import canny
from scipy import ndimage as ndi
from scipy.signal import fftconvolve


def kernel_conv(size, tol):
    eje = np.arange(-size, size + 1)
    dx, dy, dz = np.meshgrid(eje, eje, eje, indexing="ij")
    r_xy = np.hypot(dx, dy)
    r_cono = np.abs(dz) / np.sqrt(2.0)
    kernel = ((np.abs(r_xy - r_cono) <= tol ) & (np.abs(dz) >= 1)).astype(np.float64)



def transformada_hough(bordes, n_angulos):
    xs, ys, zs = np.where(bordes)
    nx, ny, nz = bordes.shape
    acumulador = np.zeros((nx, ny, nz), dtype=float)
    thetas = np.linspace(0, 2 * np.pi, n_angulos, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    for z0 in range(0, nz, 1):
        r = np.abs(zs - z0) * (1.0 / np.sqrt(2.0))
        x0 = xs[:, None] - r[:, None] * cos_t[None, :]
        y0 = ys[:, None] - r[:, None] * sin_t[None, :]

        ix0 = np.rint(x0).astype(int)
        iy0 = np.rint(y0).astype(int)

        
        valido = (ix0 >= 0) & (ix0 < nx) & (iy0 >= 0) & (iy0 < ny)
        np.add.at(acumulador[:, :, z0], (ix0[valido], iy0[valido]), 1.0)

    # suavizamos
    acum_suave = ndi.gaussian_filter(acumulador, sigma=1.0)
    return acumulador, acum_suave
    