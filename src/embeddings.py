from deepface import DeepFace
import numpy as np

MODEL_NAME = "Facenet"


def get_embedding(image_path):
    result = DeepFace.represent(
        img_path=image_path,
        model_name=MODEL_NAME,
        detector_backend="mtcnn",
    )
    embedding = np.array(result[0]["embedding"])
    return embedding