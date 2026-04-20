import streamlit as st
from PIL import Image
import os

from cbir import recherche_image


st.title("CBIR Intelligent")

st.write("Téléverser l'image ici")


uploaded_file = st.file_uploader(
    "Choisir une image",
    type=['jpg', 'jpeg', 'png', 'bmp']
)


k = st.slider(
    "Nombre d'images similaires",
    1,
    10,
    5
)


distance = st.selectbox(
    "Choisir la distance",
    ['euclidienne', 'canberra', 'cosinus']
)


if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption='Image requête',
        width=300
    )

    save_path = os.path.join(
        'uploads',
        uploaded_file.name
    )

    image.save(save_path)

    if st.button("Rechercher"):

        classe, resultats = recherche_image(
            save_path,
            k,
            distance
        )

        st.success(
            "Classe prédite : " + classe
        )

        st.subheader(
            "Images similaires"
        )

        for path, dist in resultats:

            st.image(
                path,
                caption=str(dist),
                width=200
            )