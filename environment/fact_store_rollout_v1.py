"""
VERL rollout registry entrypoint.

VERL imports `environment.fact_store_rollout_v1.FactStoreRolloutV1` when
`actor_rollout_ref.rollout.name=fact_store`.
"""

from environment.rollout import FactAgentRollout, FactStoreRolloutV1  # noqa: F401
