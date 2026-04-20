import os
import numpy as np

from descriteurs import glcm, haralick_feat, bitdesc_feat, concat


def extraction(chemin_dossier):

    list_glcm = []
    list_haralick = []
    list_bitdesc = []
    list_concat = []

    for root, _, files in os.walk(chemin_dossier):

        for file in files:

            if file.lower().endswith(
                ('.png', '.jpg', '.jpeg', '.bmp')
            ):

                path_relative = os.path.relpath(
                    os.path.join(root, file)
                )

                path = os.path.join(root, file)

                class_name = os.path.basename(root)

                carac_glcm = glcm(path)
                carac_haralick = haralick_feat(path)
                carac_bitdesc = bitdesc_feat(path)
                carac_concat = concat(path)

                list_glcm.append(
                    carac_glcm + [class_name, path_relative]
                )

                list_haralick.append(
                    carac_haralick + [class_name, path_relative]
                )

                list_bitdesc.append(
                    carac_bitdesc + [class_name, path_relative]
                )

                list_concat.append(
                    carac_concat + [class_name, path_relative]
                )

                print(path_relative)

    Signatures_glcm = np.array(list_glcm, dtype=object)
    Signatures_haralick = np.array(list_haralick, dtype=object)
    Signatures_bitdesc = np.array(list_bitdesc, dtype=object)
    Signatures_concat = np.array(list_concat, dtype=object)

    np.save(
        'signatures/Signatures_glcm.npy',
        Signatures_glcm
    )

    np.save(
        'signatures/Signatures_haralick.npy',
        Signatures_haralick
    )

    np.save(
        'signatures/Signatures_bitdesc.npy',
        Signatures_bitdesc
    )

    np.save(
        'signatures/Signatures_concat.npy',
        Signatures_concat
    )


def main():
    extraction('dataset/')


if __name__ == '__main__':
    main()