import hashlib
import time
from typing import Dict, List, Any, Tuple
import lancedb
import pyarrow as pa

EMBEDDING_DIM = 384  # Dimension for BAAI/bge-small-en-v1.5

# Defines the structure of the clean vector table in LanceDB, including metadata fields and the vector field.
DOCUMENTS_SCHEMA = pa.schema([
    pa.field("doc_id", pa.string()),
    pa.field("sha256", pa.string()),
    pa.field("source", pa.string()),
    pa.field("word_count", pa.int32()),
    pa.field("timestamp", pa.int64()),
    pa.field("text", pa.string()),
    pa.field("vector", pa.list_(pa.float32(), EMBEDDING_DIM)),
])

# Defines the structure of the dead-letter queue (DLQ) table in LanceDB, which stores records that failed processing.
DLQ_SCHEMA = pa.schema([
    pa.field("doc_id", pa.string()),
    pa.field("raw_payload", pa.string()),
    pa.field("error_type", pa.string()),
    pa.field("retry_count", pa.int32()),
    pa.field("failed_at", pa.int64()),
])


class LanceStorageClient:
    def __init__(self, db_uri: str = "./data/lancedb_store"):
        self.db_uri = db_uri
        # creates an embedded serverless db stored directly on disk
        self.db = lancedb.connect(self.db_uri)
        self._init_tables()

    # initializes the required tables in LanceDB if they do not already exist
    def _init_tables(self) -> None:
        existing = self.db.table_names()
        if "documents" not in existing:
            self.db.create_table("documents", schema=DOCUMENTS_SCHEMA)
        if "dead_letter_queue" not in existing:
            self.db.create_table("dead_letter_queue", schema=DLQ_SCHEMA)

    def filter_unseen_and_valid(
        self, raw_records: List[Dict[str, Any]], min_words: int = 20
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """
        Applies metadata validation and server-side predicate pushdown against LanceDB
        to eliminate low-quality and exact-duplicate records before dispatching to workers.
        """
        stats = {
            "raw_count": len(raw_records),
            "invalid_filtered": 0,
            "exact_dup_filtered": 0,
        }

        candidates: List[Dict[str, Any]] = []
        seen_hashes_in_batch = set()

        for rec in raw_records:
            # strips whitespace
            text = (rec.get("text") or "").strip()
            word_count = len(text.split())
            # checks if the record meets the minimum word count requirement
            if word_count < min_words:
                stats["invalid_filtered"] += 1
                continue

            # hashes to see if the word is already seen before in this batch
            doc_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if doc_hash in seen_hashes_in_batch:
                stats["exact_dup_filtered"] += 1
                continue

            seen_hashes_in_batch.add(doc_hash)
            candidates.append({
                "doc_id": str(rec.get("doc_id", doc_hash[:16])),
                "sha256": doc_hash,
                "source": str(rec.get("source", "default")),
                "word_count": word_count,
                "timestamp": int(rec.get("timestamp", time.time())),
                "text": text,
            })

        if not candidates:
            return [], stats

        # Server-side SQL predicate pushdown in LanceDB
        table = self.db.open_table("documents")
        if table.count_rows() > 0:
            quoted_hashes = ", ".join(f"'{c['sha256']}'" for c in candidates)
            existing_arrow = (
                table.search()
                .where(f"sha256 IN ({quoted_hashes})")
                .select(["sha256"])
                .to_arrow()
            )
            existing_hashes = set(existing_arrow["sha256"].to_pylist())
        else:
            existing_hashes = set()

        unseen_records = []
        for c in candidates:
            if c["sha256"] in existing_hashes:
                stats["exact_dup_filtered"] += 1
            else:
                unseen_records.append(c)

        return unseen_records, stats

    # Writes a batch of valid and unseen records to the LanceDB documents table.
    def write_documents(self, arrow_table: pa.Table) -> int:
        if arrow_table.num_rows == 0:
            return 0
        table = self.db.open_table("documents")
        table.add(arrow_table)
        return table.version
    
    # Writes records that failed processing to the dead-letter queue (DLQ) table in LanceDB.
    def write_dlq(self, dlq_records: List[Dict[str, Any]]) -> None:
        if not dlq_records:
            return
        table = self.db.open_table("dead_letter_queue")
        arrow_dlq = pa.Table.from_pylist(dlq_records, schema=DLQ_SCHEMA)
        table.add(arrow_dlq)