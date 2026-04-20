from skimage.feature import graycomatrix, graycoprops
from mahotas.features import haralick
from BiT import bio_taxo

import cv2
import numpy as np

def glcm(chemin):
    data = cv2.imread(chemin, 0)

    co_occurence = graycomatrix(
        data,
        [1],
        [np.pi/2],
        symmetric=False,
        normed=False
    )

    contrast = graycoprops(co_occurence, 'contrast')[0,0]
    homogeneity = graycoprops(co_occurence, 'homogeneity')[0,0]
    energy = graycoprops(co_occurence, 'energy')[0,0]
    dissimilarity = graycoprops(co_occurence, 'dissimilarity')[0,0]
    correlation = graycoprops(co_occurence, 'correlation')[0,0]
    ASM = graycoprops(co_occurence, 'ASM')[0,0]

    features = [
        contrast,
        homogeneity,
        energy,
        correlation,
        dissimilarity,
        ASM
    ]

    features = [float(x) for x in features]

    return features


def haralick_feat(chemin):
    data = cv2.imread(chemin, 0)

    features = haralick(data).mean(0).tolist()

    features = [float(x) for x in features]

    return features


def bitdesc_feat(chemin):
    data = cv2.imread(chemin, 0)

    features = bio_taxo(data)

    features = [float(x) for x in features]

    return features


def concat(chemin):
    return glcm(chemin) + haralick_feat(chemin) + bitdesc_feat(chemin)