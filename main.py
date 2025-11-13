corpus = [
  "La programación dinámica es una técnica de optimización.",
  "El algoritmo de Dijkstra encuentra el camino más corto en un grafo.",
  "Los árboles binarios de búsqueda permiten búsquedas eficientes.",
  "Los grafos dirigidos pueden tener ciclos.",
  "Python es un lenguaje de programación popular para inteligencia artificial."
]

from sentence_transformers import SentenceTransformer

# Cargar el modelo de embeddings
modelo = SentenceTransformer('all-MiniLM-L6-v2')

# Generar embeddings para el corpus
corpus_embeddings = modelo.encode(corpus)

# Imprimir la forma de los embeddings
print(f"Forma de los embeddings: {corpus_embeddings. shape}")
