import shutil
import tempfile
import pytest
import lancedb

from src.coordinator.scheduler import DistributedIngestionCoordinator


@pytest.fixture
def temp_db_uri():
    temp_dir = tempfile.mkdtemp(prefix="lance_test_")
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


def test_server_side_pushdown_and_minhash_dedup(temp_db_uri):
    coord = DistributedIngestionCoordinator(
        db_uri=temp_db_uri, num_workers=1, batch_size=10, lsh_threshold=0.85
    )

    base_text = (
        "Distributed systems architecture requires careful coordination across stateful worker "
        "nodes to prevent cascading failures and optimize data ingestion latency at scale. "
        "By pushing metadata predicates down to the columnar storage engine and maintaining "
        "an in-memory locality sensitive hashing index across workers, pipelines eliminate "
        "redundant neural embedding compute before GPU allocation occurs."
    )
    records = [
        {"doc_id": "unique_1", "text": base_text + " Variant A."},
        {"doc_id": "exact_dup_1", "text": base_text + " Variant A."},
        {"doc_id": "near_dup_1", "text": base_text + " Variant B."},
        {"doc_id": "too_short", "text": "Short noisy text."},
    ]

    summary = coord.run_ingestion_stream(records, min_words=15)
    assert summary["raw_count"] == 4
    assert summary["invalid_filtered"] == 1
    assert summary["exact_dup_filtered"] == 1
    assert summary["near_dup_filtered"] == 1
    assert summary["embedded_count"] == 1

    # Re-ingesting the exact same batch should be 100% caught by server-side LanceDB pushdown
    second_summary = coord.run_ingestion_stream(records, min_words=15)
    assert second_summary["exact_dup_filtered"] == 2
    assert second_summary["near_dup_filtered"] == 1
    assert second_summary["embedded_count"] == 0


def test_dlq_isolation_and_circuit_breaker_halt(temp_db_uri):
    # Set a strict 20% failure threshold and small evaluation window
    coord = DistributedIngestionCoordinator(
        db_uri=temp_db_uri,
        num_workers=1,
        batch_size=5,
        max_failure_rate=0.20,
    )
    coord.circuit_breaker.min_records_for_eval = 4

    distinct_topics = [
        "alpha astrophysics supernova radiation",
        "beta molecular crispr gene editing",
        "gamma subterranean tectonic plate shifts",
        "delta macroeconomic sovereign bond yields",
        "epsilon compiler register allocation graphs",
        "zeta oceanic thermohaline circulation currents",
        "eta Byzantine fault tolerant consensus protocols",
        "theta relativistic gravitational wave interferometry",
        "iota counterfactual regret minimization games",
        "kappa zero knowledge succinct non-interactive arguments",
    ]

    records = []
    for i in range(10):
        topic = distinct_topics[i]
        # Make 60% of records corrupt (with unique text so LSH doesn't dedup them)
        if i % 2 == 0 or i == 1:
            text = (
                f"__CORRUPT_PAYLOAD__ {topic} repeated uniquely for document {i * 104729} "
                f"to ensure low Jaccard similarity across all test shards in batch {topic}."
            )
        else:
            text = (
                f"Healthy record covering {topic} with completely clean tokens and "
                f"sufficient word count to pass ingestion validation checks {i * 524287}."
            )
        records.append({"doc_id": f"rec_{i}", "text": text})

    summary = coord.run_ingestion_stream(records, min_words=12)

    assert summary["dlq_count"] >= 3
    assert summary["halted_by_safeguard"] is True
    assert summary["circuit_breaker"]["state"] == "OPEN"

    # Verify corrupt records were safely written to the dead_letter_queue table in LanceDB
    db = lancedb.connect(temp_db_uri)
    dlq_table = db.open_table("dead_letter_queue")
    assert dlq_table.count_rows() == summary["dlq_count"]

    # Verify dynamic safeguard update recovers state when threshold is relaxed
    updated = coord.circuit_breaker.update_safeguard(new_max_failure_rate=0.90, reset_if_healthy=True)
    assert updated["state"] == "CLOSED"