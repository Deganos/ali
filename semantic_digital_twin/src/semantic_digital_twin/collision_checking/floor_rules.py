"""
Collision rules about the floors a robot stands on.
"""

from __future__ import annotations

from dataclasses import dataclass

from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck
from semantic_digital_twin.collision_checking.collision_rules import AllowCollisionRule
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from semantic_digital_twin.world import World

# %% floors


@dataclass(kw_only=True)
class AllowCollisionWithFloors(AllowCollisionRule):
    """
    Allows collisions between a robot and every floor of its world, including the floors
    added after the robot.
    """

    robot: AbstractRobot
    """
    The robot that may touch the floors.
    """

    def _update(self, world: World) -> None:
        self.allowed_collision_pairs = {
            CollisionCheck.create_and_validate(robot_body, floor_body)
            for floor in world.get_semantic_annotations_by_type(Floor)
            for floor_body in floor.bodies_with_collision
            for robot_body in self.robot.bodies_with_collision
        }
