from src.embeddings import get_embedding
from src.database import add_person

vector1 = get_embedding("test.jpg")
add_person("Sharmila", vector1)

vector2 = get_embedding("test2.jpg")
add_person("Justin Bieber", vector2)

print("Database built.")