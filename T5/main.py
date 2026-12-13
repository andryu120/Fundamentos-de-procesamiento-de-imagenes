import scipy.io as io
import numpy as np
import cv2
import matplotlib.pyplot as plt
from borde import canny


if __name__ == "__main__":
    data = io.loadmat('tarea5.mat')
    vol = data["example"] 
    bordes = canny(vol, 2, 0.25, 0.7)

    plt.imshow(bordes[:, :, 80], cmap="gray")
    
    plt.colorbar()
    plt.show()