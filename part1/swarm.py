import asyncio
import copy
import logging
import random
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(__name__)


class ResearchAgent: 
    def __init__(self, agent_id: str, speciality: str): 
        self.agent_id = agent_id 
        self.speciality = speciality 
        self.shared_context = {} # per-agent context store 
        
    async def research(self, query: str, context: dict) -> dict:
        """Simulates an LLM call. Returns a finding."""
        await asyncio.sleep(random.uniform(0.1, 0.5)) 
        return { 
            "agent": self.agent_id, 
            "finding": f"Result for {query} from {self.agent_id}: [detailed analysis]"
        }


@dataclass
class SwarmResult:
    """Result of a query processing."""
    query_id: str
    conclusion: str
    confidence: float
    metadata: Dict[str, Any]


class RouterStrategy(ABC):
    """Strategy for routing a query to the appropriate agents."""
    @abstractmethod
    def route(self, query: str, agents: List[ResearchAgent]) -> List[ResearchAgent]:
        pass


class AggregatorStrategy(ABC):
    """Strategy for aggregating the results of a query."""
    @abstractmethod
    def aggregate(self, results: List[dict], weights: Dict[str, float]) -> dict:
        pass


class KeywordRouter(RouterStrategy):
    """A simple router that routes a query to the appropriate agents based on the keywords in the query."""
    def route(self, query: str, agents: List[ResearchAgent]) -> List[ResearchAgent]:
        keywords = set(query.lower().split())
        return [
            a for a in agents 
            if any(k in a.speciality.lower() for k in keywords) or "generalist" in a.speciality.lower()
        ]


class WeightedConsensusAggregator(AggregatorStrategy):
    """A simple aggregator that aggregates the results of a query based on the weights of the agents."""
    def aggregate(self, results: List[dict], weights: Dict[str, float]) -> dict:
        valid_results = [r for r in results if not isinstance(r, Exception)]
        if not valid_results:
            return {"conclusion": "All agents failed.", "confidence": 0.0}
            
        valid_results.sort(key=lambda r: weights.get(r["agent"], 1.0), reverse=True)
        best = valid_results[0]
        
        return {
            "conclusion": f"Synthesized Consensus: {best['finding']} (Supported by {len(valid_results)} agents)",
            "confidence": weights.get(best["agent"], 1.0)
        }


class AgentSwarm:
    def __init__(
        self, 
        agents: List[ResearchAgent], 
        weights: Dict[str, float], 
        router: RouterStrategy,
        aggregator: AggregatorStrategy,
        token_ceiling: int = 10000,
        max_concurrency: int = 5
    ):
        self.agents = agents
        self.weights = weights
        self.router = router
        self.aggregator = aggregator
        self.token_ceiling = token_ceiling
        self.tokens_used = 0
        self.semaphore = asyncio.Semaphore(max_concurrency)

    async def _research_task(self, agent: ResearchAgent, query: str, context: dict) -> dict:
        """ task for a single agent to research a query."""

        cost_estimate = len(query.split()) + len(str(context).split()) + 20
        if self.tokens_used + cost_estimate > self.token_ceiling:
            raise PermissionError(f"Token budget exceeded: {self.tokens_used + cost_estimate}/{self.token_ceiling}")
        self.tokens_used += cost_estimate
        
        try:
            async with self.semaphore:
                return await agent.research(query, copy.deepcopy(context)) # deepcopy to isolate context
        except Exception as e:
            logger.error(f"Agent {agent.agent_id} failed: {str(e)}")
            self.tokens_used -= cost_estimate
            raise 

    async def research_task(self, query: str, context: dict = None, trace: set = None, query_id: str = None) -> SwarmResult:
        context = context or {}
        trace = trace.copy() if trace else set()
        query_id = query_id or str(uuid.uuid4())[:8]

        query_sig = query.strip().lower()
        if query_sig in trace:
            logger.error(f"[{query_id}] Cycle detected. Halting chain.")
            raise RecursionError(f"Logic loop detected for query: '{query}'")
        trace.add(query_sig)

        logger.info(f"[{query_id}] Processing: '{query}'")

        # 1. Task routing that dispatches to relevant agents only, not a broadcast to all
        selected_agents = self.router.route(query, self.agents)
        if not selected_agents:
            logger.warning(f"[{query_id}] No agents routed.")
            return SwarmResult(query_id, "No relevant agents found.", 0.0, {})

        tasks = [
            self._research_task(agent, query, context) 
            for agent in selected_agents
        ]
        
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        # 5. Weighted result aggregation — agents carry speciality confidence weights; 
        # the aggregation must use them meaningfully
        synthesis = self.aggregator.aggregate(raw_results, self.weights)

        return SwarmResult(
            query_id=query_id,
            conclusion=synthesis["conclusion"],
            confidence=synthesis["confidence"],
            metadata={
                "agents_dispatched": len(selected_agents),
                "successful_responses": len([r for r in raw_results if not isinstance(r, Exception)]),
                "current_swarm_token_usage": self.tokens_used
            }
        )

    async def run_research_pipeline(self, queries: List[str], context: dict = None) -> List[SwarmResult]:
        logger.info(f"Starting batch of {len(queries)} queries...")
        tasks = [
            self.research_task(query, context, trace=set()) 
            for query in queries
        ]
        return await asyncio.gather(*tasks, return_exceptions=True)