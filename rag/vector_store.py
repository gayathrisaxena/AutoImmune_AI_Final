import faiss
import numpy as np


class FAISSVectorStore:
    """
    FAISS-based vector store for semantic retrieval.
    """

    def __init__(self, embeddings, chunks):
        self.chunks = chunks

        if embeddings is None or len(embeddings) == 0:
            raise ValueError("No embeddings were provided.")

        # Convert embeddings to FAISS-compatible format
        vectors = np.asarray(embeddings, dtype="float32")

        # Normalize vectors for cosine-similarity-style retrieval
        faiss.normalize_L2(vectors)

        # Dimension of each embedding
        dimension = vectors.shape[1]

        # Inner Product + normalized vectors ≈ cosine similarity
        self.index = faiss.IndexFlatIP(dimension)

        # Add vectors to FAISS
        self.index.add(vectors)

    def search(self, query_embedding, top_k=4):
        """
        Retrieve the most relevant chunks for a query.
        """

        query_vector = np.asarray(
            query_embedding,
            dtype="float32"
        ).reshape(1, -1)

        faiss.normalize_L2(query_vector)

        scores, indices = self.index.search(
            query_vector,
            min(top_k, len(self.chunks))
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            chunk = self.chunks[index].copy()

            chunk["similarity_score"] = float(score)

            results.append(chunk)

        return results