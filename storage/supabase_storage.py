
import os
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class SupabaseStorage:

    def __init__(self, bucket_name="enterprise-documents"):
        self.url = os.getenv("SUPABASE_URL")
        self.key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")

        if not self.url:
            raise ValueError("SUPABASE_URL is missing.")

        if not self.key:
            raise ValueError("SUPABASE_SERVICE_ROLE_KEY is missing.")

        self.client = create_client(self.url, self.key)
        self.bucket_name = bucket_name

    def upload_file(self, local_path, object_path):
        local_path = Path(local_path)

        if not local_path.is_file():
            raise FileNotFoundError(local_path)

        with local_path.open("rb") as file:
            result = self.client.storage.from_(
                self.bucket_name
            ).upload(
                path=object_path,
                file=file,
                file_options={
                    "upsert": "true",
                    "content-type": self._content_type(local_path)
                }
            )

        return result

    def download_file(self, object_path, destination_path):
        data = self.client.storage.from_(
            self.bucket_name
        ).download(object_path)

        destination_path = Path(destination_path)
        destination_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )
        destination_path.write_bytes(data)

        return destination_path

    def delete_file(self, object_path):
        return self.client.storage.from_(
            self.bucket_name
        ).remove([object_path])

    @staticmethod
    def _content_type(path):
        extension = Path(path).suffix.lower()

        content_types = {
            ".txt": "text/plain",
            ".pdf": "application/pdf",
            ".docx": (
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            )
        }

        return content_types.get(
            extension,
            "application/octet-stream"
        )
