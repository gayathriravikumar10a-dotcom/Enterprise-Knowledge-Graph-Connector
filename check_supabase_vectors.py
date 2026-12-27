
from vector_store.supabase_store import SupabaseVectorStore

store = SupabaseVectorStore()

test_id = "supabase_vector_test_001"

chunks = [
    {
        "chunk_id": f"{test_id}_chunk_0",
        "text": (
            "Temporary test evidence: Project Zephyr "
            "is an experimental cloud knowledge retrieval system."
        ),
        "metadata": {
            "document_id": test_id,
            "original_filename": "vector_test.txt",
            "source": "vector_test.txt",
            "chunk_index": 0,
        },
    }
]

try:
    before = store.count()
    print("Initial vector count:", before)

    inserted = store.add_documents(chunks)
    print("Inserted chunks:", inserted)

    after_insert = store.count()
    print("Count after insertion:", after_insert)

    results = store.search(
        "What is Project Zephyr?",
        top_k=5
    )

    found = any(
        item["chunk_id"] == f"{test_id}_chunk_0"
        for item in results
    )

    print("Similarity search successful:", found)

    documents = store.list_documents()

    listed = any(
        item["document_id"] == test_id
        for item in documents
    )

    print("Document listing successful:", listed)

finally:
    deleted = store.delete_document(test_id)
    print("Test chunks deleted:", deleted)

    final_count = store.count()
    print("Final vector count:", final_count)

    store.close()
