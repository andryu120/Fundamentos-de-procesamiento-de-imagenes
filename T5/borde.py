import scipy.io as sio
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
import skimage as ski


def supresion_no_maximos(magnitud, gx, gy, gz):
    norma = np.hypot(np.hypot(gx, gy), gz)
    # dividir por la norma
    ux = np.divide(gx, norma, out=np.zeros_like(gx, dtype=float), where=norma > 0)
    uy = np.divide(gy, norma, out=np.zeros_like(gy, dtype=float), where=norma > 0)
    uz = np.divide(gz, norma, out=np.zeros_like(gz, dtype=float), where=norma > 0)

    # cuantizar
    qx = np.rint(ux).astype(int)
    qy = np.rint(uy).astype(int)
    qz = np.rint(uz).astype(int)

    M = np.pad(magnitud, 1)
    nx, ny, nz = magnitud.shape
    resultado = np.zeros_like(magnitud)

    clave_x = np.where((qx < 0) | ((qx == 0) & (qy < 0)) | ((qx == 0) & (qy == 0) & (qz < 0)), -qx, qx)
    clave_y = np.where((qx < 0) | ((qx == 0) & (qy < 0)) | ((qx == 0) & (qy == 0) & (qz < 0)), -qy, qy)
    clave_z = np.where((qx < 0) | ((qx == 0) & (qy < 0)) | ((qx == 0) & (qy == 0) & (qz < 0)), -qz, qz)

    direcciones_3d = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    for dx, dy, dz in direcciones_3d:

        mascara = (clave_x == dx) & (clave_y == dy) & (clave_z == dz)
        if not np.any(mascara):
            continue
        
        adelante = M[1 + dx : 1 + dx + nx, 1 + dy : 1 + dy + ny, 1 + dz : 1 + dz + nz]
        atras = M[1 - dx : 1 - dx + nx, 1 - dy : 1 - dy + ny, 1 - dz : 1 - dz + nz]

        es_maximo = mascara & (magnitud >= adelante) & (magnitud >= atras)
        resultado[es_maximo] = magnitud[es_maximo]
    return resultado


def histeresis(nms, bajo, alto):
    etiquetas = ski.measure.label(nms > bajo, connectivity=3)   # cada grupo conectado recibe un número
    grupos_con_fuertes = np.unique(etiquetas[nms > alto])
    return np.isin(etiquetas, grupos_con_fuertes[grupos_con_fuertes > 0])

def canny(vol, sigma, bajo, alto):
    vol = vol.astype(np.float64)  
    suavizada = ndi.gaussian_filter(vol, sigma=sigma)
    gy = ndi.sobel(suavizada, axis=0)
    gx = ndi.sobel(suavizada, axis=1)
    gz = ndi.sobel(suavizada, axis=2)
    magnitud = np.sqrt(gx**2 + gy**2 + gz**2)
    angulo = np.degrees(np.arctan2(gy, gx)) % 180   # sólo importa la dirección, no el sentido: de 0° a 180°
    nms = supresion_no_maximos(magnitud,gx, gy, gz)
    bordes = histeresis(nms, bajo, alto)

    return bordes





        