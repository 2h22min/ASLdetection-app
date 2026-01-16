"""Fase 3: API Flask
Esta aplicação web disponibiliza o modelo de classificação de gestos do
alfabeto em ASL através de uma API REST por HTTP.
Baseada no exemplo da week.12/iris_API.py visto nas aulas.
"""
# TODO: Tratamento de Erros: Implementar validação de dados e tratamento de exceções
import numpy as np
import logging
from flask import Flask, request, jsonify
from SignAlphaSet_predictions import clf, preproc_data  # load classifier
from hand_landmark_extractor import HandLandmarkExtractor


# define logging format and level
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO)

# get the classes names
labels = clf.classes_.tolist()
logging.info(f"Classes: {labels}")

# get the features names
# columns = extractor.
# logging.info(f"Columns: {columns}")

app = Flask(__name__)

extractor = HandLandmarkExtractor()
extractor.close()   # free unused resources (MediaPipe HandLandmarker task)

@app.route("/usage")
@app.route("/")
def usage():
    """Return the usage of the API"""
    # TODO (Formato de Entrada: JSON com coordenadas dos landmarks)
    return jsonify(
        {
            "JSON_structure": "",
            "usage example": "http://<host>:<port>/" + "/".join(map(str, [5.1,	3.5, 1.4,0.2]))
        }
    )

@app.route('/predict', methods=['POST'])
def predict():
    """Return classification of hand gesture data from JSON
    
    This endpoint takes landmarks coordinates from hands and classifies the
    ASL gesture with a MLP model.
    """
    hands_data = request.json
    logging.info(f"Hands data received. Preprocessing")
    instance = preproc_data(extractor.hands_data_to_dataframe(hands_data))
    logging.info(f"Data preprocessed")
    
    # use trained model to predict the class for the given instance
    probs = clf.predict_proba(instance)
    # the probability model of SVC differs from its classification algorithm so
    # these results can sometimes be inconsistent with those from predict()
    pred = clf.predict(instance)[0]
    logging.info(f"Prediction done")
    # convert numpy array result to a list
    probs = probs.tolist()[0]

    # get index of the class with the highest probability
    idx = labels.index(pred)

    return jsonify(
        {
            "class": pred,
            "confidence": probs[idx],
            "probs": dict(zip(labels, [round(x, 6) for x in probs])),
            "code": 200
        }
    ), 200

@app.errorhandler(404)
def not_found(e):
    return jsonify(
        {
            "code": e.code,
            "usage": usage().json
        }
    ), 404

if __name__ == "__main__":
    app.run(port=5002)
