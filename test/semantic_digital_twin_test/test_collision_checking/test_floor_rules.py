"""
Tests of the collision rule about the floors a robot stands on.
"""

from __future__ import annotations

import pytest

from krrood_spatial_math.spatial_types import Point3
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from semantic_digital_twin.world import World

# %% fixtures


@pytest.fixture
def floor_added_below_hsr(hsr_world_copy: World) -> Floor:
    """
    A floor below the HSR, added once the robot is set up, as a controller's world
    receives the scene of a plan.
    """
    with hsr_world_copy.modify_world():
        return Floor.create_with_new_body_from_polytope_in_world(
            name="floor",
            world=hsr_world_copy,
            floor_polytope=[
                Point3(-1, -1, 0),
                Point3(-1, 1, 0),
                Point3(1, 1, 0),
                Point3(1, -1, 0),
            ],
        )


# %% floors


def test_hsr_may_touch_a_floor_added_after_it(
    hsr_world_copy: World, floor_added_below_hsr: Floor
) -> None:
    """
    Collision avoidance checks no body against a floor added to the world of the HSR
    after the robot was set up.
    """
    hsr_world_copy.collision_manager.update_collision_matrix()

    floor_checks = [
        check
        for check in hsr_world_copy.collision_manager.collision_matrix.collision_checks
        if floor_added_below_hsr.root in (check.body_a, check.body_b)
    ]
    assert floor_checks == []
