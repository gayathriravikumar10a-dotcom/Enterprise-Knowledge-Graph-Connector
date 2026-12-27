
from pathlib import Path
from storage.supabase_storage import SupabaseStorage

storage = SupabaseStorage()

local_file = Path("storage_test.txt")
object_path = "deployment-test/storage_test.txt"

try:
    print("Uploading test file...")
    storage.upload_file(local_file, object_path)
    print("Upload successful!")

    print("Downloading test file...")
    downloaded = storage.download_file(
        object_path,
        "storage_test_downloaded.txt"
    )
    print("Download successful:", downloaded.exists())

    print("Downloaded content:")
    print(downloaded.read_text(encoding="utf-8"))

finally:
    print("Deleting cloud test file...")
    storage.delete_file(object_path)
    print("Cloud test file deleted.")
