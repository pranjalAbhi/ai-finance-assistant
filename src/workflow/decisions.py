
from typing import Literal
from pydantic import BaseModel, Field


class OrchestratorDecision(BaseModel):
    selected_agent: Literal[
        "finance_qa",
        "synthesize"
    ] = Field(
        description="Next node to execute"
    )

    rationale: str = Field(
        description="Brief explanation for the selection"
    )
