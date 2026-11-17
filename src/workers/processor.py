import time
from typing import Dict, List, Any, Tuple
import pyarrow as pa
import ray
from datasketch import MinHash, MinHashLSH
from fastembed import TextEmbedding

from src.storage.lance_client import DOCUMENTS_SCHEMA
from src.workers.retry_dlq import (
    execute_with_backoff,
    build_dlq_record,
    TransientWorkerError,
    CorruptPayloadError,
)


def compute_minhash(text: str, num_perm: int = 128, shingle_size: int = 5) -> MinHash:
    """Computes a MinHash signature over character n-grams for near-duplicate detection."""
    m = MinHash(num_perm=num_perm)
    normalized = " ".join(text.lower().split())
    if len(normalized) < shingle_size:
        m.update(normalized.encode("utf-8"))
        return m
    for i in range(len(normalized) - shingle_size + 1):
        shingle = normalized[i : i + shingle_size].encode("utf-8")
        m.update(shingle)
    return m


@ray.remote
class MinHashDedupActor:
    """
    Stateful Ray coordinator actor maintaining an in-memory Locality Sensitive Hashing (LSH)
    index to filter near-duplicate documents across distributed workers.
    """

    def __init__(self, threshold: float = 0.85, num_perm: int = 128):
        self.num_perm = num_perm
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)

    def check_and_insert_batch(self, doc_ids: List[str], signatures: List[MinHash]) -> List[bool]:
        """
        Atomically checks if each signature is a near-duplicate of an existing document.
        Returns a boolean mask: True if unique (and inserted), False if near-duplicate.
        """
        is_unique_mask: List[bool] = []
        for doc_id, sig in zip(doc_ids, signatures):
            matches = self.lsh.query(sig)
            if matches:
                is_unique_mask.append(False)
            else:
                if doc_id not in self.lsh.keys:
                    self.lsh.insert(doc_id, sig)
                is_unique_mask.append(True)
        return is_unique_mask


@ray.remote(num_cpus=1)
class IngestionWorker:
    """
    Stateful Ray worker that loads the ONNX embedding model once into memory,
    filters near-duplicates via MinHash LSH, handles transient retries, and outputs Arrow tables.
    """

    def __init__(self, lsh_actor_handle: Any, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.lsh_actor = lsh_actor_handle
        self.embed_model = TextEmbedding(model_name=model_name)

    def _embed_single_or_batch(
        self, records: List[Dict[str, Any]], inject_transient_rate: float = 0.0
    ) -> List[List[float]]:
        for r in records:
            if "__CORRUPT_PAYLOAD__" in r["text"]:
                raise CorruptPayloadError("Detected corrupt token sequence in payload")
        if inject_transient_rate > 0.0 and time.time() % 1.0 < inject_transient_rate:
            raise TransientWorkerError("Simulated transient embedding timeout / HTTP 429")

        texts = [r["text"] for r in records]
        embeddings_gen = self.embed_model.embed(texts)
        return [vec.tolist() for vec in embeddings_gen]

    def process_batch(
        self,
        records: List[Dict[str, Any]],
        inject_transient_rate: float = 0.0,
    ) -> Tuple[pa.Table, List[Dict[str, Any]], Dict[str, Any]]:
        start_time = time.perf_counter()
        metrics = {
            "input_count": len(records),
            "near_dup_filtered": 0,
            "embedded_count": 0,
            "dlq_count": 0,
            "retries_triggered": 0,
            "latency_ms": 0.0,
        }

        if not records:
            empty_table = pa.Table.from_pylist([], schema=DOCUMENTS_SCHEMA)
            return empty_table, [], metrics

        # 1. Compute MinHash signatures locally on worker CPU
        doc_ids = [r["doc_id"] for r in records]
        signatures = [compute_minhash(r["text"]) for r in records]

        # 2. Query distributed LSH index actor to drop near-duplicates before embedding
        unique_mask: List[bool] = ray.get(
            self.lsh_actor.check_and_insert_batch.remote(doc_ids, signatures)
        )

        unique_records = []
        for rec, is_unique in zip(records, unique_mask):
            if is_unique:
                unique_records.append(rec)
            else:
                metrics["near_dup_filtered"] += 1

        if not unique_records:
            empty_table = pa.Table.from_pylist([], schema=DOCUMENTS_SCHEMA)
            metrics["latency_ms"] = (time.perf_counter() - start_time) * 1000.0
            return empty_table, [], metrics

        # 3. Attempt fast batch embedding with exponential backoff
        vectors, attempts, err = execute_with_backoff(
            self._embed_single_or_batch,
            unique_records,
            inject_transient_rate=inject_transient_rate,
        )
        metrics["retries_triggered"] += attempts

        valid_rows: List[Dict[str, Any]] = []
        dlq_rows: List[Dict[str, Any]] = []

        if vectors is not None:
            for rec, vec in zip(unique_records, vectors):
                row = dict(rec)
                row["vector"] = vec
                valid_rows.append(row)
        else:
            # Batch failed (e.g., contained a corrupt record): isolate bad records individually
            for rec in unique_records:
                single_vec, rec_attempts, rec_err = execute_with_backoff(
                    self._embed_single_or_batch,
                    [rec],
                    inject_transient_rate=0.0,
                )
                metrics["retries_triggered"] += rec_attempts
                if single_vec is not None:
                    row = dict(rec)
                    row["vector"] = single_vec[0]
                    valid_rows.append(row)
                else:
                    dlq_rows.append(build_dlq_record(rec, rec_err or err or "UnknownError", rec_attempts))

        metrics["embedded_count"] = len(valid_rows)
        metrics["dlq_count"] = len(dlq_rows)
        metrics["latency_ms"] = (time.perf_counter() - start_time) * 1000.0

        arrow_table = pa.Table.from_pylist(valid_rows, schema=DOCUMENTS_SCHEMA)
        return arrow_table, dlq_rows, metrics