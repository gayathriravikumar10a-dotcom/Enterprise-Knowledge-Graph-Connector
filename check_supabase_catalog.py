
from ingestion.supabase_document_manager import SupabaseDocumentManager

manager = SupabaseDocumentManager()

test_id = "supabase_catalog_test_001"

document = {
    "source": "catalog_test.txt",
    "metadata": {
        "document_id": test_id,
        "source": "catalog_test.txt",
        "file_type": "txt",
    },
    "total_chunks": 1,
    "chunks": [
        {
            "chunk_id": f"{test_id}_chunk_0",
            "text": "This is a temporary Supabase catalogue test.",
            "metadata": {
                "document_id": test_id,
                "source": "catalog_test.txt",
            },
        }
    ],
}

try:
    result = manager.register(document, replace=True)
    print("Register successful:", result["duplicate"])

    saved = manager.get_document(test_id)
    print("Retrieve successful:", saved["metadata"]["source"])

    listed = manager.list_documents(file_type="txt")
    print("List successful:", any(
        item["document_id"] == test_id for item in listed
    ))

    print("Delete successful:", manager.delete_document(test_id))

    try:
        manager.get_document(test_id)
        print("ERROR: Test record still exists.")
    except KeyError:
        print("Cleanup verified: test record removed.")

except Exception as error:
    print("Test failed:", type(error).__name__)
    print(str(error))
    manager.delete_document(test_id)
