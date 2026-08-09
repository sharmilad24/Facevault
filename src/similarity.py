import numpy as np


def euclidean_distance(vector_a, vector_b):
    a = np.array(vector_a)
    b = np.array(vector_b)
    return float(np.linalg.norm(a - b))