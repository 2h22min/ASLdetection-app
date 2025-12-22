"""Fase 1: Preprocessamento e Extração de Landmarks
Este programa transforma o dataset SignAlphaSet noutro estruturado das
representações compactas de cada imagem, baseadas nos pontos-chave (landmarks)
das mãos, e guarda-o no ficheiro "compactASL.csv".
"""
import cv2
import os
from hand_landmark_extractor import HandLandmarkExtractor


DS_ROOTDIR = 'SignAlphaSet'  # relative path of root directory of the dataset
CSV_OUTPUT_PATH = "compactASL.csv"

extractor = HandLandmarkExtractor(min_detection_confidence=0.7,
                                  suppress_warnings=False)

# 1. Itere sobre todas as pastas do dataset SignAlphaSet (A-Z).
letters = []
for dirpath, subdir_names, filenames in os.walk(DS_ROOTDIR):
    if letters:
        try:
            hands_data = []
            for filename in filenames:  # loop through images of current letter
                # Extract landmarks from image
                image = cv2.imread(os.path.join(dirpath, filename))    
                hands_data.extend(extractor.process_image_landmarks(image))

            # Atualiza CSV (append) com cada letra
            df = extractor.hands_data_to_dataframe(hands_data)
            file_exists = os.path.exists(CSV_OUTPUT_PATH)
            df.to_csv(CSV_OUTPUT_PATH, mode='a', header=not file_exists, index=False)
            print(f"Saved {dirpath[-1]} to csv")
        except Exception as e:
            print(f"Error saving {dirpath[-1]} to csv: {e}")

    else:    # first iteration at root directory
        assert(subdir_names), ("Verify relative path of dataset in DS_ROOTDIR."
            " Expected root directory with a subdirectory for each letter, "
            "but got no subdirectories.")
        # save list of letters of alphabet (subdirectories' names)
        letters = subdir_names
# 2. Para cada imagem, utilize a classe HandLandmarkExtractor para extrair os landmarks
# das mãos.
# 3. Cada landmark devolvido pela classe contém a informação da mão (esquerda ou direita) e
# as coordenadas dos pontos-chave da mão, representado por coordenadas tridimensionais
# (x, y, z).
# 4. A letra correspondente (label) é a letra que o gesto representa e obtém-se através da pasta
# onde a imagem se encontra.
# Resultado Esperado: Um novo dataset estruturado contendo:
# • Coordenadas dos landmarks das mãos (21 pontos por mão, num total de 63 valores)
# • Identificação da mão (esquerda/direita)
# • Label da letra correspondente (A-Z)

extractor.close()
