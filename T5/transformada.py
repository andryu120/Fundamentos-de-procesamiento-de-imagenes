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
    kernel[r_cono > 0] /= r_cono[r_cono > 0]    
    return kernel



def transformada_hough(bordes):
    
    kernel = kernel_conv(size=25, tol= 0.6)
    acumulador = fftconvolve(bordes.astype(np.float64), kernel, mode = "same")

    # suavizamos
    acum_suave = ndi.gaussian_filter(acumulador, sigma=1.0)

    # encontrar maximos
    max_local = (acum_suave == ndi.maximum_filter(acum_suave, size=15))
    coords = np.argwhere(max_local)
    valores = acum_suave[max_local]

    # ordenar los 5 primeros
    top5_idx = np.argsort(valores)[::-1][:5]
    vertices = coords[top5_idx]

    return  vertices, valores[top5_idx], acum_suave
    