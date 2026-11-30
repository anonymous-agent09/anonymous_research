

from pydantic import BaseModel, Field

class RAGCorrectnessResult(BaseModel):
    correctness_score: int = Field(description="Score from 0 to 4")
    reasoning: str = Field(description="Explanation of the evaluation")


class EvaluationResult(BaseModel):
    context_relevance: int = Field(description="Score from 0 to 2")
    correctness: int = Field(description="Score from 0 to 2")
    faithfulness: int = Field(description="Score from 0 to 2")
    reasoning: str = Field(description="Explanation of the evaluation")