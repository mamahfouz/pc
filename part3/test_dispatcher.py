import asyncio
import pytest
from dispatcher import TokenBudgetDispatcher

@pytest.mark.asyncio
async def test_token_budget_correctness():
    """Test that simulates 5 tasks that each want to use 40 tokens, with a total budget of 100."""

    budget = 100
    dispatcher = TokenBudgetDispatcher(token_budget=budget, max_concurrent=10)
    gate = asyncio.Event()
    execution_count = 0

    async def mock_llm_call():
        nonlocal execution_count
        execution_count += 1
        return {"tokens_used": 40}

    async def constrained_dispatch():
        await gate.wait()
        return await dispatcher.dispatch(mock_llm_call)

    tasks = [asyncio.create_task(constrained_dispatch()) for _ in range(5)]
    await asyncio.sleep(0.01)
    gate.set()
    results = await asyncio.gather(*tasks, return_exceptions=True)

    successes = [r for r in results if isinstance(r, dict)]
    failures = [r for r in results if isinstance(r, RuntimeError)]

    # With the Lock, only 2 should get through (2 * 40 = 80). 
    assert len(successes) == 2, f"Expected 2 successes, got {len(successes)}"
    assert len(failures) == 3
    assert dispatcher.tokens_used == 80