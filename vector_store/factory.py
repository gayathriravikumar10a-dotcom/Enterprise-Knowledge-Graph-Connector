
import os


def create_vector_store(collection_name="enterprise_documents"):
    """Create the configured vector store.

    Import only the selected backend to reduce unnecessary memory usage.
    """
    backend = os.getenv("STORAGE_BACKEND", "local").strip().lower()

    if backend == "local":
        from vector_store.chroma_store import ChromaVectorStore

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
