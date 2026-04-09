import os
from typing import List, Literal, Optional
from pydantic import BaseModel, Field
from openai import OpenAI


class FaithfulnessReport(BaseModel):
    claims: List[str] = Field(description="Individual factual statements found in the response.")
    verdicts: List[bool] = Field(description="True if the claim is supported by the context, False otherwise.")

class RelevanceReport(BaseModel):
    reasoning: str = Field(description="Brief explanation of why the response is or isn't relevant.")
    score: float = Field(description="Score between 0.0 and 1.0.")

class FailureAnalysis(BaseModel):
    category: Literal["retrieval_miss", "context_pollution", "chunk_boundary", "ranking_failure", "ok"]
    reasoning: str

# --- Main Evaluator Class ---

class RetrievalEvaluator:
    def __init__(self, api_key: Optional[str] = None):
        """
        Initializes the evaluator with an OpenAI client.
        Assumes OPENAI_API_KEY is in environment if not provided.
        """
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = "gpt-4o-2024-08-06" # Model supporting structured outputs

    def faithfulness_score(self, response: str, retrieved_chunks: list[str]) -> float:
        """
        Design: Claim Decomposition (RAGAS style).
        Process: The LLM breaks the response into atomic statements and verifies 
        each against the context. 
        """
        context_block = "\n\n".join([f"Chunk {i}: {c}" for i, c in enumerate(retrieved_chunks)])
        
        prompt = (
            "Verify if the following response is grounded in the context provided. "
            "Extract every factual claim and determine if it is explicitly supported."
            f"\n\nCONTEXT:\n{context_block}\n\nRESPONSE:\n{response}"
        )

        completion = self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[{"role": "system", "content": "You are an expert auditor for factual consistency."},
                      {"role": "user", "content": prompt}],
            response_format=FaithfulnessReport,
        )
        
        report = completion.choices[0].message.parsed
        if not report.claims:
            return 1.0
        return round(sum(report.verdicts) / len(report.claims), 2)

    def context_precision(self, retrieved_chunks: list[str], relevant_chunk_ids: list[int]) -> float:
        """
        Measures the quality of the retrieval ranking (Mean Average Precision logic).
        Design: Mathematical calculation based on known ground truth indices.
        Trade-off: Fast and objective, but requires labeled 'relevant_chunk_ids'.
        """
        if not relevant_chunk_ids:
            return 0.0
        
        score = 0.0
        hits = 0
        for i, _ in enumerate(retrieved_chunks):
            if i in relevant_chunk_ids:
                hits += 1
                score += hits / (i + 1)
        
        return round(score / len(relevant_chunk_ids), 2)

    def answer_relevance(self, query: str, response: str) -> float:
        """
        Measures how well the response addresses the user's intent.
        Design: LLM reasoning.
        Trade-off: Catches 'correct but unhelpful' answers better than cosine similarity.
        """
        prompt = (
            "Assess how relevant the response is to the original query. "
            "Ignore factual accuracy for a moment—does the response actually attempt to answer the question?"
            f"\n\nQUERY: {query}\nRESPONSE: {response}"
        )

        completion = self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format=RelevanceReport,
        )
        return round(completion.choices[0].message.parsed.score, 2)

    def failure_category(
        self, query: str, response: str, retrieved_chunks: list[str]
    ) -> str:
        """
        Performs root-cause analysis on a RAG failure.
        Design: Multi-context Reasoning.
        Trade-off: High diagnostic value, though costs 1 LLM call.
        """
        context_block = "\n\n".join(retrieved_chunks)
        prompt = (
            "Analyze this RAG interaction and categorize the failure. "
            f"\nQUERY: {query}\nCONTEXT: {context_block}\nRESPONSE: {response}\n\n"
            "Definitions:\n"
            "- retrieval_miss: the correct information was not retrieved at all\n"
            "- context_pollution: irrelevant or contradicting chunks were included.\n"
            "- chunk_boundary: the correct information was split across a chunk boundary and lost.\n"
            "- ranking_failure: the correct chunk existed but was ranked outside TOP_K.\n"
            "- ok: The response is correct and grounded."
        )

        completion = self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format=FailureAnalysis,
        )
        return completion.choices[0].message.parsed.category

