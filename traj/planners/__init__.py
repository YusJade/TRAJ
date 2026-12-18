"""State-aware hierarchical motion planners for StackCube-v1 and PlugCharger-v1."""

from .base import BaseTaskPlanner, StageInterceptor
from .plug_charger import PlugChargerPlanner
from .stack_cube import StackCubePlanner
from ..envs.maniskill_env import SingleArmEnvBase, canonical_task_id


def create_planner(env: SingleArmEnvBase) -> BaseTaskPlanner:
    task_id = canonical_task_id(env.task_id)
    if task_id == "StackCube-v1":
        return StackCubePlanner(env)
    if task_id == "PlugCharger-v1":
        return PlugChargerPlanner(env)
    raise ValueError(f"No planner registered for task '{task_id}'.")


__all__ = [
    "BaseTaskPlanner",
    "StageInterceptor",
    "StackCubePlanner",
    "PlugChargerPlanner",
    "create_planner",
]
