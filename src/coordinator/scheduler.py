import time
from typing import Iterable, List, Dict, Any, Tuple
import psutil
import ray

from src.storage.lance_client import LanceStorageClient
from src.workers.processor import MinHashDedupActor, IngestionWorker
from src.coordinator.circuit_breaker import RolloutCircuitBreaker


def chunk_iterable(data: Iterable[Dict[str, Any]], batch_size: int) -> Iterable[List[Dict[str, Any]]]:
    batch: List[Dict[str, Any]] = []
    for item in data:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


class DistributedIngestionCoordinator:
    """
    Coordinates server-side predicate pushdown, bounded Ray worker dispatching with
    streaming backpressure, LanceDB commits, and circuit-breaker rollout safeguards.
    """

    def __init__(
        self,
        db_uri: str = "./data/lancedb_store",
        num_workers: int = 2,
        batch_size: int = 250,
        lsh_threshold: float = 0.85,
        max_failure_rate: float = 0.15,
    ):
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True, log_to_driver=False)

        self.storage = LanceStorageClient(db_uri=db_uri)
        self.num_workers = num_workers
        self.batch_size = batch_size
        self.max_in_flight = num_workers * 2  # Strict backpressure bound

        self.circuit_breaker = RolloutCircuitBreaker(max_failure_rate=max_failure_rate)
        self.lsh_actor = MinHashDedupActor.remote(threshold=lsh_threshold)
        self.workers = [
            IngestionWorker.remote(self.lsh_actor) for _ in range(num_workers)
        ]

    def _collect_completed_future(
        self, future: ray.ObjectRef, summary: Dict[str, Any]
    ) -> bool:
        """Waits on a finished Ray task, commits outputs to LanceDB, and checks circuit breaker."""
        arrow_table, dlq_rows, worker_metrics = ray.get(future)

        if arrow_table.num_rows > 0:
            version = self.storage.write_documents(arrow_table)
            summary["latest_lance_version"] = version

        if dlq_rows:
            self.storage.write_dlq(dlq_rows)

        summary["near_dup_filtered"] += worker_metrics["near_dup_filtered"]
        summary["embedded_count"] += worker_metrics["embedded_count"]
        summary["dlq_count"] += worker_metrics["dlq_count"]
        summary["retries_triggered"] += worker_metrics["retries_triggered"]

        is_healthy = self.circuit_breaker.record_batch_outcome(
            total_processed=worker_metrics["input_count"],
            dlq_count=worker_metrics["dlq_count"],
        )
        return is_healthy

    def run_ingestion_stream(
        self,
        raw_stream: Iterable[Dict[str, Any]],
        min_words: int = 20,
        inject_transient_rate: float = 0.0,
    ) -> Dict[str, Any]:
        start_time = time.perf_counter()
        process = psutil.Process()
        peak_ram_mb = process.memory_info().rss / (1024 * 1024)

        summary: Dict[str, Any] = {
            "raw_count": 0,
            "invalid_filtered": 0,
            "exact_dup_filtered": 0,
            "near_dup_filtered": 0,
            "embedded_count": 0,
            "dlq_count": 0,
            "retries_triggered": 0,
            "latest_lance_version": 0,
            "halted_by_safeguard": False,
        }

        in_flight_futures: List[ray.ObjectRef] = []
        worker_idx = 0

        for raw_batch in chunk_iterable(raw_stream, self.batch_size):
            # 1. Server-side predicate pushdown & metadata validation before dispatching
            unseen_records, filter_stats = self.storage.filter_unseen_and_valid(
                raw_batch, min_words=min_words
            )
            summary["raw_count"] += filter_stats["raw_count"]
            summary["invalid_filtered"] += filter_stats["invalid_filtered"]
            summary["exact_dup_filtered"] += filter_stats["exact_dup_filtered"]

            if not unseen_records:
                continue

            # 2. Enforce streaming backpressure when queue hits max_in_flight
            if len(in_flight_futures) >= self.max_in_flight:
                ready_refs, in_flight_futures = ray.wait(in_flight_futures, num_returns=1)
                for ref in ready_refs:
                    if not self._collect_completed_future(ref, summary):
                        summary["halted_by_safeguard"] = True
                        break

            if summary["halted_by_safeguard"]:
                for ref in in_flight_futures:
                    ray.cancel(ref, force=False)
                in_flight_futures.clear()
                break

            # 3. Round-robin dispatch to stateful Ray workers
            worker = self.workers[worker_idx % self.num_workers]
            worker_idx += 1
            future = worker.process_batch.remote(
                unseen_records, inject_transient_rate=inject_transient_rate
            )
            in_flight_futures.append(future)

            current_ram_mb = process.memory_info().rss / (1024 * 1024)
            if current_ram_mb > peak_ram_mb:
                peak_ram_mb = current_ram_mb

        # 4. Drain remaining in-flight batches if not halted
        while in_flight_futures and not summary["halted_by_safeguard"]:
            ready_refs, in_flight_futures = ray.wait(in_flight_futures, num_returns=1)
            for ref in ready_refs:
                if not self._collect_completed_future(ref, summary):
                    summary["halted_by_safeguard"] = True
                    for pending in in_flight_futures:
                        ray.cancel(pending, force=False)
                    in_flight_futures.clear()
                    break

        elapsed_sec = time.perf_counter() - start_time
        total_skipped = (
            summary["invalid_filtered"]
            + summary["exact_dup_filtered"]
            + summary["near_dup_filtered"]
        )
        compute_saved_pct = (
            (total_skipped / summary["raw_count"] * 100.0) if summary["raw_count"] > 0 else 0.0
        )

        summary["elapsed_sec"] = round(elapsed_sec, 2)
        summary["throughput_docs_per_sec"] = (
            round(summary["raw_count"] / elapsed_sec, 1) if elapsed_sec > 0 else 0.0
        )
        summary["compute_saved_pct"] = round(compute_saved_pct, 1)
        summary["peak_driver_ram_mb"] = round(peak_ram_mb, 1)
        summary["circuit_breaker"] = self.circuit_breaker.get_status()

        return summary