"""Fase 2: Teste do Modelo de Classificação Treinado
Esta aplicação testa o modelo treinado extraindo landmarks e enviando-os para
o mesmo para obter a respetiva previsão do gesto.
"""
import pickle
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score
from SignAlphaSet_landmarks import *


IMAGES_PATH = './asl-alphabet-test'
SAVED_MODEL = 'models/signalpha.pkl'

def preproc_data(data):
    """Return data with the same preprocessing applied to training data.

    Replace 'hand' categorical column with 'hand_Right' binary column.
    """
    data.insert(len(data.columns), "hand_Right", data['hand'] == 'Right')
    return data.drop(columns=["hand"])


with open(SAVED_MODEL, 'rb') as f:
    clf = pickle.load(f)

if __name__ == '__main__':
    landmarks_data = extract_img_landmarks(IMAGES_PATH)
    y_test = landmarks_data["label"]
    data = landmarks_data.drop(columns=["label"])
    preprocessed_data = preproc_data(data)
    y_pred = clf.predict(preprocessed_data)
    print("accuracy:", accuracy_score(y_test, y_pred),
        "\nprecision:", precision_score(y_test, y_pred, average='macro'),
        "\nrecall:", recall_score(y_test, y_pred, average='macro'),
        "\nF1:", f1_score(y_test, y_pred, average='macro'),
        "\nlog loss:", log_loss(y_test, clf.predict_proba(preprocessed_data))
    )
