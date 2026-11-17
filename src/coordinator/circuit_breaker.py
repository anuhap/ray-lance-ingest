from collections import deque
from typing import Deque, Dict, Any, Tuple, Optional

class RolloutCircuitBreaker:
    """
    Rolling-window circuit breaker that monitors batch failure rates across distributed
    workers and automatically halts ingestion when error thresholds are breached.
    """

    def __init__(
        self,
        max_failure_rate: float = 0.15,
        window_size: int = 10,
        min_records_for_eval: int = 20,
    ):
        self.max_failure_rate = max_failure_rate
        self.window_size = window_size
        self.min_records_for_eval = min_records_for_eval
        self.history: Deque[Tuple[int, int]] = deque(maxlen=window_size)
        self.state: str = "CLOSED"  # CLOSED = healthy, OPEN = halted
        self.halt_reason: Optional[str] = None

    def record_batch_outcome(self, total_processed: int, dlq_count: int) -> bool:
        """
        Logs batch results and evaluates whether the safeguard threshold was breached.
        Returns True if the pipeline is healthy (CLOSED), False if tripped (OPEN).
        """
        if self.state == "OPEN":
            return False

        if total_processed > 0:
            self.history.append((total_processed, dlq_count))

        window_total = sum(t for t, _ in self.history)
        window_failures = sum(f for _, f in self.history)

        if window_total >= self.min_records_for_eval:
            current_rate = window_failures / window_total
            if current_rate > self.max_failure_rate:
                self.state = "OPEN"
                self.halt_reason = (
                    f"Safeguard triggered: rolling failure rate {current_rate:.1%} "
                    f"exceeded threshold {self.max_failure_rate:.1%}"
                )
                return False

        return True

    def update_safeguard(self, new_max_failure_rate: float, reset_if_healthy: bool = True) -> Dict[str, Any]:
        """Dynamically updates the failure threshold and recalculates health status."""
        self.max_failure_rate = new_max_failure_rate
        window_total = sum(t for t, _ in self.history)
        window_failures = sum(f for _, f in self.history)
        current_rate = (window_failures / window_total) if window_total > 0 else 0.0

        if reset_if_healthy and current_rate <= self.max_failure_rate:
            self.state = "CLOSED"
            self.halt_reason = None
        elif current_rate > self.max_failure_rate:
            self.state = "OPEN"
            self.halt_reason = (
                f"Safeguard triggered after threshold update: {current_rate:.1%} > {self.max_failure_rate:.1%}"
            )

        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        window_total = sum(t for t, _ in self.history)
        window_failures = sum(f for _, f in self.history)
        current_rate = (window_failures / window_total) if window_total > 0 else 0.0
        return {
            "state": self.state,
            "max_failure_rate": self.max_failure_rate,
            "current_rolling_failure_rate": round(current_rate, 4),
            "window_batches_tracked": len(self.history),
            "halt_reason": self.halt_reason,
        }