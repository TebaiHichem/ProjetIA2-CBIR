import numpy as np
from scipy.spatial import distance
from scipy.spatial.distance import cosine


def euclidienne(v1, v2):
    v1 = np.array(v1).astype(float)
    v2 = np.array(v2).astype(float)

    dist = np.sqrt(np.sum((v1 - v2) ** 2))

    return dist


def manahattan(v1, v2):
    v1 = np.array(v1).astype(float)
    v2 = np.array(v2).astype(float)

    dist = np.sum(np.abs(v1 - v2))

    return dist


def chebyshev(v1, v2):
    v1 = np.array(v1).astype(float)
    v2 = np.array(v2).astype(float)

    dist = np.max(np.abs(v1 - v2))

    return dist


def canberra(v1, v2):
    return distance.canberra(v1, v2)

def cosinus(v1, v2):
    return cosine(v1, v2)