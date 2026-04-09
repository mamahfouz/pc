"""
- Lines with bug: 
  <> if self.tokens_used >= self.token_budget:
  <> self.tokens_used += tokens

- In asyncio, while only one task runs at a time, execution pauses at every await. 
- Between checking for the tokens used and incrementing it, there is an await fn() which allows other tasks to run.
- During this pause, the event loop switches to other tasks. 
- Those tasks perform their own check based on stale tokens_used data because the initial task hasn't had the chance to update the total yet.
- Trigger conditions and effect:
  - Multiple concurrent calls to dispatch() that overlap while waiting for fn() to resolve.
  - The dispatcher will significantly exceed the token_budget. 
  - Multiple coroutines will pass the budget check simultaneously essentially committing to spending tokens that aren't actually available, leading to 
  uncontrolled resource consumption...
"""
import asyncio
import time
import random
from dataclasses import dataclass
from typing import Callable, Awaitable
from enum import Enum

class CircuitState(Enum):
    CLOSED = 'closed' # Normal — requests pass through
    OPEN = 'open' # Tripped — reject all requests
    HALF_OPEN = 'half_open' # Probing — allow one attempt

@dataclass
class CircuitBreaker:
    failure_threshold: int = 5
    recovery_timeout: float = 30.0
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    last_failure_time: float = 0.0

    def record_failure(self):
        self.failure_count += 1
        self.last_failure_time = time.monotonic()
        if self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN

    def record_success(self):
        self.failure_count = 0
        self.state = CircuitState.CLOSED

    def can_attempt(self) -> bool:
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            if time.monotonic() - self.last_failure_time > self.recovery_timeout:
                self.state = CircuitState.HALF_OPEN
                return True
            return False
        return True # HALF_OPEN: allow one probe class

class TokenBudgetDispatcher:
    def __init__(self, token_budget: int, max_concurrent: int = 10):
        self.token_budget = token_budget
        self.tokens_used = 0
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.circuit_breaker = CircuitBreaker()

        # FIX: lock to prevent updating tokens_used or circuit_breaker concurrently
        self.lock = asyncio.Lock()

    async def dispatch(self, fn: Callable[[], Awaitable[dict]]) -> dict:
        """Dispatch one LLM call, enforcing the token budget."""
        async with self.lock:
            # FIX: check circuit breaker before entering the semaphore
            if not self.circuit_breaker.can_attempt():
                raise RuntimeError('Circuit breaker is OPEN')
            # FIX: check budget before entering the semaphore
            if self.tokens_used >= self.token_budget:
                raise RuntimeError('Token budget exceeded')

        async with self.semaphore:
            try:
                result = await fn()
                # FIX: lock again to update tokens_used and circuit_breaker safely
                async with self.lock:
                    tokens = result.get('tokens_used', 0)
                    if self.tokens_used + tokens > self.token_budget:
                        raise RuntimeError('Token budget exceeded')
                    self.tokens_used += tokens
                    self.circuit_breaker.record_success()
                return result
            except Exception as e:
                async with self.lock:
                    self.circuit_breaker.record_failure()
                raise

    async def dispatch_with_backoff(
        self, 
        fn: Callable[[], Awaitable[dict]], 
        max_retries: int = 3, 
        base_delay: float = 1.0,
    ) -> dict:
        """ Retry fn up to max_retries times with exponential backoff 
        and full jitter. Raise the last exception if all retries fail. """ 
        for attempt in range(max_retries + 1):
            try:
                return await self.dispatch(fn)
            except Exception as e:
                if attempt == max_retries:
                    raise
                sleep_limit = base_delay * (2 ** attempt)
                delay = random.uniform(0, sleep_limit)
                await asyncio.sleep(delay)

    def budget_remaining(self) -> int:
        """Return how many tokens remain in the budget."""
        return max(0, self.token_budget - self.tokens_used)

    def reset(self) -> None:
        """Reset token counter and circuit breaker to initial state."""
        self.tokens_used = 0
        self.circuit_breaker.state = CircuitState.CLOSED
        self.circuit_breaker.failure_count = 0
        self.circuit_breaker.last_failure_time = 0.0