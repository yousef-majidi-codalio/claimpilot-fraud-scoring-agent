"""ClaimPilot fraud risk scoring agent.

A long-running LangGraph agent that evaluates a submitted auto-insurance claim
across three tools (perceptual hash duplicate check, prior loss history and
regional labour rate benchmarks) and answers with the composite fraud score,
risk tier, explainability flags and the straight-through-processing verdict.
"""

__all__ = ["__version__"]

__version__ = "1.0.0"
