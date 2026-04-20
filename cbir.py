import numpy as np
import joblib

from descriteurs import concat
from distances import euclidienne, canberra, cosinus

def recherche_image(
    image_path,
    k=5,
    methode='euclidienne'
):

    model = joblib.load(
        'models/best_model.pkl'
    )

    data = np.load(
        'signatures/Signatures_concat.npy',
        allow_pickle=True
    )

    query = concat(image_path)

    classe_predite = model.predict(
        [query]
    )[0]

    resultats = []

    for row in data:

        features = row[:-2]
        classe = row[-2]
        path = row[-1]

        if classe == classe_predite:

            features = np.array(
                features
            ).astype(float)

            if methode == 'euclidienne':

                dist = euclidienne(
                    query,
                    features
                )

            elif methode == 'canberra':

                dist = canberra(
                    query,
                    features
                )

            else :

                dist = cosinus(
                    query,
                    features
                )

            resultats.append(
                (path, dist)
            )

    resultats = sorted(
        resultats,
        key=lambda x: x[1]
    )

    return classe_predite, resultats[:k]