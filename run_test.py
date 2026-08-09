from src.embeddings import get_embedding
from src.similarity import euclidean_distance

vector1 = get_embedding("test.jpg")
vector2 = get_embedding("test2.jpg")

distance = euclidean_distance(vector1, vector2)

print("Distance between the two photos:")
print(distance)