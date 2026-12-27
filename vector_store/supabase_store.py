
import os
import json
import psycopg
from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from psycopg.types.json import Jsonb


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class SupabaseVectorStore:

    def __init__(
        self,
        collection_name="enterprise_documents",
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.database_url = os.getenv("SUPABASE_DB_URL")

        if not self.database_url:
            raise ValueError(
                "SUPABASE_DB_URL missing. Check your .env file."
            )

        self.collection_name = collection_name

        self.model_name = model_name
        self._model = None
    
    def _connect(self):
        return psycopg.connect(
            self.database_url,
            connect_timeout=15,
            sslmode="require"
        )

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

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True
        )

        records = []

        for chunk, text, embedding in zip(
            chunks, texts, embeddings
        ):
            metadata = self._clean_metadata(
                chunk.get("metadata", {})
            )

            chunk_id = chunk.get("chunk_id")

            if not chunk_id:
                raise ValueError("Every chunk must have a chunk_id.")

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
                    str(float(value)) for value in embedding
                ) + "]"
            ))
        @property
        def model(self):
            """Load the embedding model only when embeddings are required."""
            if self._model is None:
               self._model = SentenceTransformer(self.model_name)

            return self._model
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

        embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )[0]

        vector_string = "[" + ",".join(
            str(float(value)) for value in embedding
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
