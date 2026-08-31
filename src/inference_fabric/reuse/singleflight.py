from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass(slots=True)
class InFlight:
    event: threading.Event = field(default_factory=threading.Event)
    started_ns: int = field(default_factory=time.perf_counter_ns)
    waiters: int = 0


class SingleFlightCoordinator:
    """Collapse concurrent identical cache misses into one backend request.

    This coordinator is intentionally in-memory and process-local. Durable reuse
    remains owned by the response store; single-flight only prevents a local
    thundering herd while the first cacheable response is being produced.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._flights: dict[str, InFlight] = {}

    def claim(self, key: str) -> tuple[bool, InFlight]:
        with self._lock:
            flight = self._flights.get(key)
            if flight is None:
                flight = InFlight()
                self._flights[key] = flight
                return True, flight
            flight.waiters += 1
            return False, flight

    def release(self, key: str, flight: InFlight) -> None:
        with self._lock:
            if self._flights.get(key) is flight:
                self._flights.pop(key, None)
            flight.event.set()

    def active(self) -> int:
        with self._lock:
            return len(self._flights)
