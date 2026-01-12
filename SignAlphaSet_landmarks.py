"""Fase 1: Preprocessamento e Extração de Landmarks
Este programa transforma o dataset SignAlphaSet noutro estruturado das
representações compactas de cada imagem, baseadas nos pontos-chave (landmarks)
das mãos, e guarda-o no ficheiro "compactASL.csv".
"""
import cv2
import os
from hand_landmark_extractor import HandLandmarkExtractor, pd


DS_ROOTDIR = './SignAlphaSet' # path of root dir of the dataset
CSV_OUTPUT_PATH = "./compactASL.csv"

def extract_img_landmarks(path, append_csv_path = None):
    extractor = HandLandmarkExtractor(min_detection_confidence=0.7,
                                      suppress_warnings=False)
    all_data = []
    try:
        for dirpath, subdir_names, filenames in os.walk(path):
        # all directories within given directory path
            try:
                assert filenames
                hands_data = [] # collect data in each (sub)folder separately
                label = os.path.basename(dirpath)   # label data with its folder name
                for image_fname in filenames:  # ASL gesture images in current folder
                # extract hand landmarks from each image
                    print("\rExtracting data from image:", image_fname, end="")
                    image = cv2.imread(os.path.join(dirpath, image_fname))
                    hands_data.extend(extractor.process_image_landmarks_bounded(image))

                df = extractor.hands_data_to_dataframe(hands_data)
                df.insert(0, "label", label) # add label (corresponding letter) column

                if append_csv_path:
                    # save data extracted from current folder into CSV (append)
                    file_exists = os.path.exists(append_csv_path)
                    df.to_csv(append_csv_path, mode='a', header=not file_exists, index=False)
                    print(f'\nSaved "{label}" to csv.')

                all_data.append(df)

            except AssertionError:
            # skip folders without image files (root/parent directory)
                continue
            except Exception as e:
                print(f'\nError extracting "{label}" data: {e}')

        return pd.concat(all_data, ignore_index=True)
    
    finally:
        extractor.close()

if __name__ == '__main__':
    extract_img_landmarks(DS_ROOTDIR, CSV_OUTPUT_PATH)
