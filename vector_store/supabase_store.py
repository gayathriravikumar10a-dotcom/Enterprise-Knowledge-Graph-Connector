
import os
import json
import math
import urllib.request
import urllib.error

import psycopg
from pathlib import Path
from dotenv import load_dotenv
from psycopg.types.json import Jsonb


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class SupabaseVectorStore:

    def __init__(
        self,
        collection_name="enterprise_documents",
        model_name=None
    ):
        self.database_url = os.getenv("SUPABASE_DB_URL")

        if not self.database_url:
            raise ValueError(
                "SUPABASE_DB_URL missing. Check your .env file."
            )

        self.account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
        self.api_token = os.getenv("CLOUDFLARE_API_TOKEN")

        if not self.account_id or not self.api_token:
            raise ValueError(
                "Cloudflare credentials missing. "
                "Check CLOUDFLARE_ACCOUNT_ID and "
                "CLOUDFLARE_API_TOKEN."
            )

        self.model_name = (
            model_name
            or os.getenv(
                "CLOUDFLARE_EMBEDDING_MODEL",
                "@cf/baai/bge-small-en-v1.5"
            )
        )

        self.collection_name = collection_name
        self.embedding_dimension = 384

        self.api_url = (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{self.account_id}/ai/run/{self.model_name}"
        )

    def _connect(self):
        return psycopg.connect(
            self.database_url,
            connect_timeout=15,
            sslmode="require"
        )

    def _generate_embeddings(self, texts):
        """Generate normalized embeddings using Cloudflare Workers AI."""

        if not texts:
            return []

        all_embeddings = []

        # Process smaller batches to limit memory usage.
        batch_size = 32

        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]

            payload = json.dumps({
                "text": batch
            }).encode("utf-8")

            request = urllib.request.Request(
                self.api_url,
                data=payload,
                headers={
                    "Authorization": f"Bearer {self.api_token}",
                    "Content-Type": "application/json"
                },
                method="POST"
            )

            try:
                with urllib.request.urlopen(
                    request,
                    timeout=60
                ) as response:
                    result = json.loads(
                        response.read().decode("utf-8")
                    )

            except urllib.error.HTTPError as error:
                error_body = error.read().decode(
                    "utf-8", errors="replace"
                )
                raise RuntimeError(
                    f"Cloudflare embedding API error "
                    f"({error.code}): {error_body}"
                ) from error

            except urllib.error.URLError as error:
                raise RuntimeError(
                    f"Could not connect to Cloudflare: {error.reason}"
                ) from error

            if not result.get("success"):
                raise RuntimeError(
                    "Cloudflare embedding request failed: "
                    + str(result.get("errors", []))
                )

            vectors = result.get("result", {}).get("data", [])

            if len(vectors) != len(batch):
                raise RuntimeError(
                    "Cloudflare returned an unexpected number "
                    "of embeddings."
                )

            for vector in vectors:
                if len(vector) != self.embedding_dimension:
                    raise ValueError(
                        "Unexpected embedding dimension: "
                        f"{len(vector)}"
                    )

                values = [float(value) for value in vector]

                if not all(math.isfinite(value) for value in values):
                    raise ValueError(
                        "Embedding contains invalid numeric values."
                    )

                # Normalize to unit length.
                magnitude = math.sqrt(
                    sum(value * value for value in values)
                )

                if magnitude == 0:
                    raise ValueError(
                        "Cloudflare returned a zero embedding."
                    )

                normalized = [
                    value / magnitude for value in values
                ]

                all_embeddings.append(normalized)

        return all_embeddings

    def _clean_metadata(self, metadata):
        return {
            str(key): value
            for key, value in (metadata or {}).items()
            if value is None or isinstance(
                value, (str, int, float, bool)
            )
        }

    def add_documents(self, chunks):

        if not chunks:
            return 0

        texts = [
            str(chunk.get("text", ""))
            for chunk in chunks
        ]

        if any(not text.strip() for text in texts):
            raise ValueError("Document chunks cannot be empty.")

        embeddings = self._generate_embeddings(texts)

        records = []

        for chunk, text, embedding in zip(
            chunks, texts, embeddings
        ):
            metadata = self._clean_metadata(
                chunk.get("metadata", {})
            )

            chunk_id = chunk.get("chunk_id")

            if not chunk_id:
                raise ValueError(
                    "Every chunk must have a chunk_id."
                )

            document_id = metadata.get("document_id")

            if not document_id:
                raise ValueError(
                    f"document_id missing in metadata for {chunk_id}"
                )

            records.append((
                str(chunk_id),
                str(document_id),
                text,
                Jsonb(metadata),
                "[" + ",".join(
                    str(value) for value in embedding
                ) + "]"
            ))

        query = """
        INSERT INTO document_chunks (
            chunk_id,
            document_id,
            content,
            metadata,
            embedding
        )
        VALUES (%s, %s, %s, %s, %s::vector)
        ON CONFLICT (chunk_id)
        DO UPDATE SET
            document_id = EXCLUDED.document_id,
            content = EXCLUDED.content,
            metadata = EXCLUDED.metadata,
            embedding = EXCLUDED.embedding
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(query, records)

        return len(records)

    def search(self, query, top_k=5):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        embedding = self._generate_embeddings([query])[0]

        vector_string = "[" + ",".join(
            str(value) for value in embedding
        ) + "]"

        sql = """
        SELECT
            chunk_id,
            content,
            metadata,
            embedding <=> %s::vector AS distance
        FROM document_chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    sql,
                    (vector_string, vector_string, top_k)
                )

                rows = cursor.fetchall()

        return [
            {
                "chunk_id": row[0],
                "text": row[1],
                "metadata": row[2],
                "distance": float(row[3])
            }
            for row in rows
        ]

    def list_documents(self, batch_size=1000):

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        sql = """
        SELECT
            document_id,
            COALESCE(
                MAX(metadata->>'original_filename'),
                MAX(metadata->>'source'),
                MAX(metadata->>'filename'),
                document_id
            ) AS filename,
            COUNT(*) AS total_chunks
        FROM document_chunks
        GROUP BY document_id
        ORDER BY filename
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(sql)
                rows = cursor.fetchall()

        return [
            {
                "document_id": row[0],
                "filename": row[1],
                "total_chunks": row[2]
            }
            for row in rows
        ]

    def delete_document(self, document_id):

        sql = """
        DELETE FROM document_chunks
        WHERE document_id = %s
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(sql, (document_id,))
                deleted = cursor.rowcount

        return deleted

    def count(self):

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT COUNT(*) FROM document_chunks"
                )
                return cursor.fetchone()[0]

    def close(self):
        pass
