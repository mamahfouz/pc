# Part 1 — Multi-Agent Swarm: Diagnosis & Redesign

## (a) Flaw Identification

(1) Majority Voting:

- **What Fails and under what conditions?** Majority voting logic will not work if the agent outputs are not exactly identical (which will always be the case for non-deterministic LLM outputs).
- **The precide failure mechanism**: Logic assumes exact string equality between agent outputs. In reality, every LLM call is non-deterministic, so the outputs will never be exactly identical. As such, every finding will appear only once and the counter will return the first agent result.
- **The production impact**: Users will always see the result from the first agent. Adding more agents will not improve the the results and you'd be wasting resources.

(2) Shared Context Corruption:

- **What Fails and under what conditions?** Code fails when multiple queries are processed concurrently via run_research_pipeline().
- **The precide failure mechanism**: Concurrent coroutines perform unsynchronized writes to the same mutable agent.shared_context dictionary, causing interleaved, non-atomic updates.
- **The production impact**: non-deterministic outputs, cross query contamination (e.g. last_query might belong to qeury A but results might belong to query B). From a user perspective, they might see inconsistent answers to the same query or get some kind of "cross-talk" effect where the answers are not related to their query.

(3) Context Explosion

- **What Fails and under what conditions?** Significant performance degradation with increasing number of agents and increasing number of queries (especially with real LLM context limits).
- **The precide failure mechanism**: Each research_task updates the shared context with the results being the output from all the agents. For N agents and Q queries, the shared context will be updated Q times, each time with N results, leading to a total of N*Q updates. This is quadratic in the number of agents and queries. Each future research() call will recieve the bloated context, leading to slower and slower response times + token usage explosion (High $$$ costs as well!).
- **The production impact**: Users will observe slower response times (rising latency), higher token usage ($$$), and potentially degraded accuracy due to context bloat.

## (c) Design Document

```mermaid
graph TD
    Client[Client / User] -->|Submit Query| Swarm[AgentSwarm Orchestrator]

    %% Internal Orchestration Steps
    Swarm -->|1. Check Constraints| Checks[Cycle Detection and Budget]
    Checks -->|2. Identify Agents| Router[RouterStrategy]
    Router -->|3. Invoke in Parallel| Agents[ResearchAgents]
    Agents -->|4. Raw Findings| Aggregator[AggregatorStrategy]
    Aggregator -->|5. Apply Weights| Synthesis[Final Synthesis]

    Synthesis -->|Return Result| Client

```

**One design decision you deliberately considered and rejected, with your reasoning:** Using an LLM-based "Synthesizer Agent" for the Aggregation Strategy. Given that the ResearchAgent outputs unstructured strings rather than standardized JSON (e.g., {hypothesis: "up", confidence: 0.9}), mathematically calculating a true consensus is impossible. The initial design consideration was to pipe all raw findings into a final, dedicated LLM call to summarize and synthesize the consensus. This was rejected in favor of a deterministic, mathematical sorting mechanism (WeightedConsensusAggregator) that promotes the finding of the highest-weighted agent. An LLM-based aggregator introduces a secondary point of failure, adds non-deterministic latency to the end of every query, and makes the token budget dynamically unpredictable right at the finish line.

---------------------------------------------------------------------------------------------------------------------------------------

# Part 2 — RAG Evaluation & Retrieval Failure Diagnosis

## (a) Failure Classification

**Query 1:**

- Failure Mode: Retrieval Miss
- Reason: The system failed because the necessary data (NAV figure for Q3 2023) was entirely absent from the corpus of retrieved chunks, leading the model to hallucinate a figure that did not exist in the provided context.

**Query 2:**

- Failure Mode: Ranking Failure
- Reason: The correct information was present in the database but was assigned a relevance score that placed it at the 6th position, which fell just outside the defined TOP_K=5 limit.

**Query 3:**

- Failure Mode: Context Polution
- Reason: Although the correct chunk was retrieved, the inclusion of a "comparable fund" chunk containing similar but irrelevant entities (Chunk E) confused the model, causing it to conflate disparate data points into a single incorrect answer.

## (c) Targeted Retrieval Improvement

**Q8: Retrieval Improvement**

- The dominant failure mode for the 3 queries is retrieval quality (specifically coverage and noise) which appeared as retrieval misses and context pollution.
- In Query 1, we missed data entirely. In Query 2, the data was just out of reach. In Query 3, we had similar but wrong context.
- As such, the core issue is precision in the context window. Fixed TOP_K is problematic.
- A possible solution is to do hybrid search with dynamic top-k expansion . use Reciprocal Rank Fusion (RRF) combined with a Contextual Relevance Threshold instead of a fixed TOP_K.
- Rationale: A fixed TOP_K = 5 is the root cause of the Ranking Failure in Query 2 (where the answer was at rank 6). However, simply increasing TOP_K to 10 would worsen the Context Pollution seen in Query 3 by injecting more "comparable fund" noise.
- By using RRF to combine BM25 (keyword) and Vector (semantic) scores, we ensure that specific terms like "Q3 2023" (Query 1) or "Alternative Credit" (Query 2) are weighted heavily. We then implement a dynamic cutoff: instead of taking exactly 5 chunks, we take all chunks with a fused score above a specific threshold.
- In Query 2, this would naturally expand the window to include the 6th chunk because it is highly relevant to the "Alternative Credit" keyword.
- In Query 3, this would likely drop the "Comparable Fund" chunk if its semantic similarity score is significantly lower than the primary "Real Assets" chunks, reducing pollution.

**Q9: Measurement and Evaluation**

- To determine if this improvement worked, we must isolate retrieval performance from the model's generation capabilities.
- Primary Metric: Hit Rate @ K and Mean Reciprocal Rank (MRR)
- What will move: MRR is the most critical metric here. If the fix works, the "correct" chunk for the Alternative Credit strategy (Query 2) should move from rank 6 to rank 1-3.
- Secondary Metric: Context Precision
- What will move: we expect the ratio of "Relevant Chunks" to "Total Retrieved Chunks" to increase.
- Evaluation Method: We would run a "Golden Dataset" through the old fixed TOP_K=5 pipeline and the new pipeline. We would specifically look for the Failure Category Distribution to shift. Success is defined as a measurable decrease in ranking_failure and context_pollution labels in our evaluation logs, specifically seeing Query 2 move from ranking_failure to ok.

---------------------------------------------------------------------------------------------------------------------------------------

# Part 4 — Advanced AI Reasoning

## (a) Theoretical Accuracy

- Let n be the number of agents, p be the probability that any individual agent is correct and q be the probability that any individual agent is incorrect. We model the probability of a majority vote being correct as a binomial distribution.
- n = 8, p = 0.92, q = 1 - p = 0.08
- A majority vote is correct if at least 5 of the 8 agents are correct.
- P(majority vote is correct) = P(at least 5 agents are correct) = P(5 correct) + P(6 correct) + P(7 correct) + P(8 correct)
- P(5 correct) = 8C5 * p^5 * q^3 = 56 * 0.92^5 * 0.08^3 = 0.018897
- P(6 correct) = 8C6 * p^6 * q^2 = 28 * 0.92^6 * 0.08^2 = 0.108659
- P(7 correct) = 8C7 * p^7 * q^1 = 8 * 0.92^7 * 0.08^1 = 0.357022
- P(8 correct) = 8C8 * p^8 * q^0 = 1 * 0.92^8 * 0.08^0 = 0.513219
- P(majority vote is correct) = 0.018897 + 0.108659 + 0.357022 + 0.513219 = **0.9978**

## (b) Production Discrepancy

- The calculation above assumes agent errors are i.i.d independent. In practice, because the agents likely share the same underlying base model, they share the same blind spots and are highly likely to fail on the exact same queries simultaneously, negating the mathematical benefit of the ensemble.
- A simple majority vote gives equal weight to all agents regardless of their specialty. On a highly specific query, the single domain expert might get it right, but the other agents may confidently hallucinate and coalesce around an incorrect answer, effectively outvoting the expert.
- Specialized agents may output the correct answer using different formats, terminologies, or levels of precision (e.g., "0.5", "1/2", "50%"). If the supervisor aggregates votes using rigid string matching, these semantically identical answers fracture into distinct minority votes, failing to reach the required 5-vote majority threshold.

# (c) Instrumentation

- Implement full logging at the supervisor level to capture each agent's identity, their exact raw text output, and how the supervisor grouped those outputs into voting blocks.
- Analyzing these logs would allow for pinpointing the exact mechanism of failure
- If the logs show a majority of agents generating the exact same incorrect text, the models share underlying blind spots.
- If the domain expert outputs the correct answer but is outvoted by a unified block of incorrect out-of-domain agents, the system suffers from flawed uniform weighting
- If the raw logs reveal that a majority actually found the correct answer but used varying output formats (e.g., "1/2" vs "0.5") that the supervisor rigidly split into separate minority buckets, the aggregation logic is breaking the consensus.

---------------------------------------------------------------------------------------------------------------------------------------