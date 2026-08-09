import json
import os
from pathlib import Path

from .similarity import euclidean_distance

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "known_faces.json"


def load_database():
    if not DB_PATH.exists():
        return {}
    with open(DB_PATH, "r") as f:
        return json.load(f)


def save_database(database):
    os.makedirs(DB_PATH.parent, exist_ok=True)
    with open(DB_PATH, "w") as f:
        json.dump(database, f)


def add_person(name, embedding, database=None):
    if database is None:
        database = load_database()

    vector_as_list = embedding.tolist()

    if name not in database:
        database[name] = []
    database[name].append(vector_as_list)

    save_database(database)
    return database


def identify(embedding, database=None):
    if database is None:
        database = load_database()

    results = []
    for name, vectors in database.items():
        best_distance = min(euclidean_distance(embedding, v) for v in vectors)
        results.append((name, best_distance))

    results.sort(key=lambda pair: pair[1])
    return results