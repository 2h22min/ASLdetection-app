"""Fase 3: API Flask
Esta aplicação web disponibiliza o modelo de classificação de gestos do
alfabeto em ASL através de uma API REST por HTTP.
Baseada no exemplo da week.12/iris_API.py visto nas aulas.
"""
import logging
from flask import Flask, request, jsonify
from werkzeug.exceptions import BadRequest, UnsupportedMediaType
from SignAlphaSet_predictions import clf, preproc_data  # load classifier
from hand_landmark_extractor import HandLandmarkExtractor


# define logging format and level
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO)

# get the classes names
labels = clf.classes_.tolist()
logging.info(f"Classes: {labels}")

app = Flask(__name__)

extractor = HandLandmarkExtractor()
extractor.close()   # free unused resources (MediaPipe HandLandmarker task)

invalid_json_msg = "Expected list/array with dictionary/object inside " \
"containing data, but got {}. See /usage for full input structure description."

@app.route("/usage")
@app.route("/")
def usage():
    """Return the usage of the API"""
    return jsonify(
        {
            "msg": "Expected input from POST request, with JSON data as given "
                "by HandLandmarkExtractor.process_image_landmarks_bounded(...,"
                    " JSON_serializable=True) method.",
            "endpoint_url": "http://localhost:5002/predict",
            "JSON_structure": '''\
[{\
    "handedness": str, \
    "landmarks": [{"name": str, "x": float, "y": float, "z": float}, ...], \
    "landmarks_normalized": [[float, float, float], ...]\
}]\
''',
        }
    )

@app.route('/predict', methods=['POST'])
def predict():
    """Return classification of hand gesture data from JSON
    
    This endpoint takes landmarks coordinates from hands and classifies the
    ASL gesture with a SVC model.
    """
    invalid_msg = False
    try:
        hands_data = request.json
        assert isinstance(hands_data, list), (
            invalid_json_msg.format(type(hands_data).__name__))
        assert isinstance(hands_data[0], dict), (
            invalid_json_msg.format(f"list with {type(hands_data[0]).__name__}"))
    except UnsupportedMediaType as e:
        return jsonify({"msg": e.description, "code": 415}), 415
    except BadRequest as e:
        invalid_msg = e.description
    except AssertionError as e:
        invalid_msg = e.args[0]
    except IndexError:
        invalid_msg = invalid_json_msg.format("empty list")
    finally:
        if invalid_msg:
            return jsonify({"msg": invalid_msg, "code": 400}), 400

    logging.info(f"Hands data received. Preprocessing")
    instance = preproc_data(extractor.hands_data_to_dataframe(hands_data))
    try:
        assert instance.shape[1] == 64
    except AssertionError:
        return usage(), 400
    else:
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
    return usage(), 404

@app.errorhandler(405)
def forbidden_method(e):
    return usage(), 405

if __name__ == "__main__":
    app.run(port=5002)
