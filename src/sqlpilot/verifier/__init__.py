"""Deterministic SQLite verifier: sandbox, AST checks, comparator, rewards."""

from sqlpilot.verifier.comparator import results_equal
from sqlpilot.verifier.rewards import compute_reward, execution_reward, reward_breakdown
from sqlpilot.verifier.sandbox import ExecutionResult, execute_readonly

__all__ = [
    "ExecutionResult",
    "compute_reward",
    "execute_readonly",
    "execution_reward",
    "results_equal",
    "reward_breakdown",
]
