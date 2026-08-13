from sentence_transformers import SentenceTransformer


# Local dense embedding model.
# No Gemini API is required.
MODEL_NAME = "all-MiniLM-L6-v2"


_embedding_model = None


def get_embedding_model():
    """
    Load the embedding model only when needed.
    """

    global _embedding_model

    if _embedding_model is None:
        _embedding_model = SentenceTransformer(MODEL_NAME)

    return _embedding_model


def create_embeddings(texts):
    """
    Convert text chunks into dense vector embeddings.
    """

    if not texts:
        return []

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return embeddings