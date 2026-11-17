import random
import shutil
import tempfile
import time
from typing import List, Dict, Any
import ray
from fastembed import TextEmbedding

from src.coordinator.scheduler import DistributedIngestionCoordinator


def generate_synthetic_corpus(total_docs: int = 2000, seed: int = 42) -> List[Dict[str, Any]]:
    """
    Generates a reproducible benchmark dataset with:
      - 44% unique valid multi-sentence technical paragraphs
      - 25% exact duplicates (across batches)
      - 20% near-duplicates (minor token mutations)
      - 10% short/low-quality noise (< 20 words)
      - 1% corrupt payloads triggering DLQ isolation
    """
    random.seed(seed)
    domains = [
        "distributed consensus protocols and raft leader election state machines",
        "columnar storage formats with zero-copy apache arrow predicate pushdown",
        "speculative decoding in autoregressive transformer inference engines",
        "quantum error correction surface codes and syndrome decoding lattices",
        "autonomous robotics visual inertial odometry and point cloud registration",
        "high-throughput vector indexing using hierarchical navigable small worlds",
        "kernel bypass networking with io_uring and rdma transport layers",
        "automated canary deployment safeguards and exponential backoff recovery",
    ]

    unique_pool: List[str] = []
    records: List[Dict[str, Any]] = []

    for i in range(total_docs):
        r = random.random()
        if r < 0.10:
            # 10% short low-quality records
            text = f"Short noisy log fragment {i} with insufficient tokens."
        elif r < 0.11:
            # 1% corrupt records
            text = (
                f"__CORRUPT_PAYLOAD__ unrecoverable binary stream at offset {i * 9973} "
                f"inside distributed ingestion shard alpha omega delta {random.choice(domains)} "
                f"with extra tokens to pass minimum word count validation checks easily."
            )
        elif r < 0.36 and unique_pool:
            # 25% exact duplicates of previously generated unique documents
            text = random.choice(unique_pool)
        elif r < 0.56 and unique_pool:
            # 20% near-duplicates (same core paragraph, minor suffix tweak)
            base = random.choice(unique_pool)
            text = base + f" Rev-{i % 9}."
        else:
            # 44% genuinely unique documents
            domain = random.choice(domains)
            vocab_tokens = [f"tok_{random.randint(1000, 99999)}" for _ in range(25)]
            text = (
                f"Document {i} analyzes {domain} under high concurrency workloads. "
                f"Empirical evaluation across cluster nodes demonstrates deterministic "
                f"behavior across {', '.join(vocab_tokens)}."
            )
            unique_pool.append(text)

        records.append({
            "doc_id": f"bench_{i}",
            "source": "benchmark_suite",
            "text": text,
        })

    return records


def run_naive_baseline(records: List[Dict[str, Any]], min_words: int = 20) -> Dict[str, Any]:
    """
    Simulates a naive sequential pipeline that embeds all incoming records first
    before performing client-side filtering and deduplication.
    """
    model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    # Warm up ONNX session once before starting timer
    _ = list(model.embed(["warmup sentence"]))

    start = time.perf_counter()
    embedded_count = 0
    batch_texts: List[str] = []

    for rec in records:
        if "__CORRUPT_PAYLOAD__" in rec["text"]:
            continue
        batch_texts.append(rec["text"])
        if len(batch_texts) >= 128:
            _ = list(model.embed(batch_texts))
            embedded_count += len(batch_texts)
            batch_texts = []

    if batch_texts:
        _ = list(model.embed(batch_texts))
        embedded_count += len(batch_texts)

    # Client-side filtering after embedding
    seen = set()
    valid_unique = 0
    for rec in records:
        text = rec["text"].strip()
        if len(text.split()) >= min_words and text not in seen:
            seen.add(text)
            valid_unique += 1

    elapsed = time.perf_counter() - start
    return {
        "elapsed_sec": round(elapsed, 2),
        "throughput_docs_per_sec": round(len(records) / elapsed, 1),
        "vectors_computed": embedded_count,
    }


def main():
    total_docs = 2000
    print(f"Generating synthetic noisy dataset ({total_docs} documents)...")
    corpus = generate_synthetic_corpus(total_docs=total_docs)

    print("\n1. Running Naive Client-Side Baseline (embeds before filtering)...")
    baseline = run_naive_baseline(corpus)
    print(
        f"   -> Baseline Time: {baseline['elapsed_sec']}s | "
        f"Throughput: {baseline['throughput_docs_per_sec']} docs/sec | "
        f"Vectors Computed: {baseline['vectors_computed']}"
    )

    temp_dir = tempfile.mkdtemp(prefix="lance_bench_")
    try:
        print("\n2. Initializing Distributed Coordinator-Worker Engine (2 Ray Workers + LanceDB)...")
        coord = DistributedIngestionCoordinator(
            db_uri=temp_dir,
            num_workers=2,
            batch_size=200,
            lsh_threshold=0.85,
            max_failure_rate=0.25,
        )

        # Warm up Ray worker ONNX models so cold model loading isn't timed
        warmup_docs = [
            {
                "doc_id": f"warm_{i}",
                "text": "Warmup distributed worker actor model initialization sequence " * 4 + f"u_{i}",
            }
            for i in range(4)
        ]
        _ = ray.get([w.process_batch.remote(warmup_docs) for w in coord.workers])

        print("   Running Distributed Pipeline (Warm Workers)...")
        distributed = coord.run_ingestion_stream(corpus, min_words=20)
        print(
            f"   -> Distributed Time: {distributed['elapsed_sec']}s | "
            f"Throughput: {distributed['throughput_docs_per_sec']} docs/sec | "
            f"Vectors Computed: {distributed['embedded_count']}"
        )

        latency_reduction_pct = (
            (baseline["elapsed_sec"] - distributed["elapsed_sec"]) / baseline["elapsed_sec"] * 100.0
        )
        compute_saved_pct = (
            (baseline["vectors_computed"] - distributed["embedded_count"])
            / baseline["vectors_computed"]
            * 100.0
        )

        print("\n" + "=" * 68)
        print("BENCHMARK RESULTS SUMMARY (Copy into README.md & Resume)")
        print("=" * 68)
        print(f"Total Input Records        : {total_docs}")
        print(f"Baseline Execution Time    : {baseline['elapsed_sec']}s ({baseline['throughput_docs_per_sec']} docs/s)")
        print(f"Distributed Execution Time : {distributed['elapsed_sec']}s ({distributed['throughput_docs_per_sec']} docs/s)")
        print(f"End-to-End Latency Cut     : {latency_reduction_pct:.1f}%")
        print(f"Embedding Compute Saved    : {compute_saved_pct:.1f}% ({distributed['embedded_count']} vs {baseline['vectors_computed']} vectors)")
        print(
            f"Breakdown of Filtered Data : {distributed['invalid_filtered']} invalid | "
            f"{distributed['exact_dup_filtered']} exact-dup | "
            f"{distributed['near_dup_filtered']} near-dup (MinHash LSH)"
        )
        print(f"Corrupt Records Isolated   : {distributed['dlq_count']} routed to LanceDB Dead-Letter Queue")
        print(f"Peak Driver Memory (RAM)   : {distributed['peak_driver_ram_mb']} MB")
        print("=" * 68)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()