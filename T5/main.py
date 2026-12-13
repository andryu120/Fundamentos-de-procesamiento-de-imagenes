import scipy.io as io
import numpy as np
import cv2
import matplotlib.pyplot as plt
from borde import canny
from transformada import transformada_hough
from graficar import visualizar_vert


if __name__ == "__main__":
    data = io.loadmat('tarea5.mat')
    vol = data["example"]
    print(vol.shape)
    bordes = canny(vol, 2, 0.25, 0.7)
    vertices, _ ,_ = transformada_hough(bordes)
    visualizar_vert(vol,vertices)

    