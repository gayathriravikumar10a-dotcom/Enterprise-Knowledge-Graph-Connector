
"""Supabase PostgreSQL catalog for processed enterprise documents."""

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import os

import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv
from psycopg.types.json import Jsonb

from ingestion.pipeline import process_document


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class SupabaseDocumentManager:
    """PostgreSQL equivalent of the local SQLite DocumentManager."""

    def __init__(self, database_url=None):
        self.database_url = database_url or os.getenv("SUPABASE_DB_URL")

        if not self.database_url:
            raise ValueError("SUPABASE_DB_URL is not configured.")

    def _connect(self):
        return psycopg.connect(
           self.database_url,
           row_factory=dict_row,
           prepare_threshold=None
        )

    def ingest(self, file_path: str, **processing_options) -> dict:
        document = process_document(file_path, **processing_options)
        return self.register(document)

    def register(self, processed_document: dict, *, replace: bool = False) -> dict:
        document = deepcopy(processed_document)
        metadata = document["metadata"]

        ingested_at = datetime.now(timezone.utc).isoformat()
        metadata["ingested_at"] = ingested_at

        for chunk in document["chunks"]:
            chunk["metadata"]["ingested_at"] = ingested_at

        query = """
            INSERT INTO documents (
                document_id, source, file_type, ingested_at, payload
            )
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (document_id)
        """

        if replace:
            query += """
                DO UPDATE SET
                    source = EXCLUDED.source,
                    file_type = EXCLUDED.file_type,
                    ingested_at = EXCLUDED.ingested_at,
                    payload = EXCLUDED.payload
                RETURNING document_id
            """
        else:
            query += " DO NOTHING RETURNING document_id"

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    query,
                    (
                        metadata["document_id"],
                        metadata["source"],
                        metadata["file_type"],
                        ingested_at,
                        Jsonb(document),
                    ),
                )

                inserted = cursor.fetchone()

                if inserted is None:
                    duplicate = True

                    cursor.execute(
                        "SELECT payload FROM documents WHERE document_id = %s",
                        (metadata["document_id"],),
                    )
                    row = cursor.fetchone()

                    if row is None:
                        raise RuntimeError(
                            "Document conflict occurred but its record was not found."
                        )

                    document = row[0]
                else:
                    duplicate = False

        return {
            "duplicate": duplicate,
            "document": document,
        }

    def get_document(self, document_id: str) -> dict:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT payload FROM documents WHERE document_id = %s",
                    (document_id,),
                )
                row = cursor.fetchone()

        if row is None:
            raise KeyError(f"Document not found: {document_id}")

        return row[0]

    def list_documents(
        self,
        *,
        file_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")

        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer")

        query = "SELECT payload FROM documents"
        params = []

        if file_type is not None:
            query += " WHERE file_type = %s"
            params.append(file_type.lower().lstrip("."))

        query += " ORDER BY ingested_at, document_id LIMIT %s OFFSET %s"
        params.extend([limit, offset])

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, params)
                rows = cursor.fetchall()

        return [
            {
                **record["metadata"],
                "total_chunks": record["total_chunks"],
            }
            for (payload,) in rows
            for record in [payload]
        ]

    def delete_document(self, document_id: str) -> bool:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM documents WHERE document_id = %s",
                    (document_id,),
                )
                return cursor.rowcount > 0
