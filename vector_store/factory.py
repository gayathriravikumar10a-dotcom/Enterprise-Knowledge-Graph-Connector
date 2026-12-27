
import os

from vector_store.chroma_store import ChromaVectorStore


def create_vector_store(collection_name="enterprise_documents"):
    """Create the configured vector store.

    Local development uses ChromaDB by default.
    Cloud deployment can use Supabase pgvector.
    """
    backend = os.getenv("STORAGE_BACKEND", "local").strip().lower()

    if backend == "local":
        return ChromaVectorStore(
            collection_name=collection_name
        )

    if backend == "supabase":
        from vector_store.supabase_store import SupabaseVectorStore

        return SupabaseVectorStore(
            collection_name=collection_name
        )

    raise ValueError(
        f"Unsupported STORAGE_BACKEND: {backend}. "
        "Choose 'local' or 'supabase'."
    )
