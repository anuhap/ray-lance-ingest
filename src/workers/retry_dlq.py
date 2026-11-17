import random
import time
from typing import Callable, TypeVar, Any, Dict, Tuple, Optional

T = TypeVar("T")


class TransientWorkerError(Exception):
    """Raised when a simulated rate limit (HTTP 429) or transient network/GPU timeout occurs."""
    pass


class CorruptPayloadError(Exception):
    """Raised when a document payload is permanently malformed and should skip retries."""
    pass


def execute_with_backoff(
    func: Callable[..., T],
    *args: Any,
    max_retries: int = 3,
    base_delay: float = 0.2,
    max_jitter: float = 0.1,
    **kwargs: Any,
) -> Tuple[Optional[T], int, Optional[str]]:
    """
    Executes a function with exponential backoff and jitter for TransientWorkerError.
    Immediately halts on CorruptPayloadError so permanently bad records go straight to DLQ.
    
    Returns: (result, attempts_made, error_type_if_failed)
    """
    attempt = 0
    while attempt <= max_retries:
        try:
            result = func(*args, **kwargs)
            return result, attempt, None
        except CorruptPayloadError as exc:
            # Permanent error: do not waste compute retrying
            return None, attempt + 1, f"CorruptPayloadError: {str(exc)}"
        except (TransientWorkerError, TimeoutError, RuntimeError) as exc:
            attempt += 1
            if attempt > max_retries:
                return None, attempt, f"{type(exc).__name__}: {str(exc)}"
            sleep_time = (base_delay * (2 ** (attempt - 1))) + random.uniform(0, max_jitter)
            time.sleep(sleep_time)
        except Exception as exc:
            return None, attempt + 1, f"UnhandledError({type(exc).__name__}): {str(exc)}"

    return None, attempt, "MaxRetriesExceeded"


def build_dlq_record(doc: Dict[str, Any], error_type: str, retry_count: int) -> Dict[str, Any]:
    """Formats a permanently failed document for the LanceDB dead_letter_queue table."""
    return {
        "doc_id": str(doc.get("doc_id", "unknown")),
        "raw_payload": str(doc.get("text", ""))[:1000],
        "error_type": error_type,
        "retry_count": retry_count,
        "failed_at": int(time.time()),
    }