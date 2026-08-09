from src.embeddings import get_embedding
from src.database import identify

new_vector = get_embedding("test3.jpg")

results = identify(new_vector)

print("Ranked from closest to farthest:")
for name, distance in results:
    print(name, round(distance, 2))