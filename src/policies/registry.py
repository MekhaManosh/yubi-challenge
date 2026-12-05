"""Thread-safe configurable policy registry producing immutable evaluation snapshots."""

from __future__ import annotations

import threading

from src.policies.models import PolicyDefinition, PolicyPack


class PolicyRegistry:
    def __init__(self, initial_pack: PolicyPack) -> None:
        self._lock = threading.RLock()
        self._pack_id = initial_pack.pack_id
        self._industry = initial_pack.industry
        self._revision = 1
        self._policies: dict[str, PolicyDefinition] = {
            p.policy_id: p.model_copy(deep=True) for p in initial_pack.policies
        }

    def snapshot(self) -> PolicyPack:
        with self._lock:
            return PolicyPack(
                pack_id=self._pack_id,
                pack_version=f"{self._pack_id}@r{self._revision}",
                industry=self._industry,
                policies=[p.model_copy(deep=True) for p in self._policies.values()],
            )

    def get_policy(self, policy_id: str) -> PolicyDefinition:
        with self._lock:
            if policy_id not in self._policies:
                raise KeyError(f"Policy not found: {policy_id}")
            return self._policies[policy_id].model_copy(deep=True)

    def list_policies(self) -> list[PolicyDefinition]:
        with self._lock:
            return [p.model_copy(deep=True) for p in self._policies.values()]

    def set_policy_enabled(self, policy_id: str, enabled: bool) -> PolicyDefinition:
        with self._lock:
            if policy_id not in self._policies:
                raise KeyError(f"Policy not found: {policy_id}")
            updated = self._policies[policy_id].model_copy(update={"enabled": enabled})
            self._policies[policy_id] = updated
            self._revision += 1
            return updated.model_copy(deep=True)

    def upsert_policy(self, policy: PolicyDefinition) -> PolicyDefinition:
        with self._lock:
            self._policies[policy.policy_id] = policy.model_copy(deep=True)
            self._revision += 1
            return policy.model_copy(deep=True)