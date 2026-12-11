"""
Searching a room for humans: driving to its middle, then turning once around there in
small steps.
"""

from __future__ import annotations

# %% imports
import math

import numpy as np
import pytest

from coraplex.perception import RoboKudoQuery, RoboKudoQueryTask
from coraplex.robot_plans.actions.composite.searching import SearchRoomForHumansAction
from coraplex.robot_plans.actions.core.navigation import (
    NavigateAction,
    PathPlanningNavigateAction,
)
from cramph.composites import TryInOrder
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Point3
from semantic_digital_twin.predefined_maps.kitchen_environment import (
    KitchenEnvironment,
)
from semantic_digital_twin.robots.hsrb import HSRB, HSRBHeadRGBDCamera
from semantic_digital_twin.semantic_annotations.semantic_annotations import Room
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world_description.geometry import Scale

from ...plan_running import expand, robot_extensions

# %% a robot in a world with rooms


@pytest.fixture
def hsr_in_the_living_room() -> HSRB:
    """
    The HSR in a kitchen environment of its own, standing in the living room.
    """
    world = WorldSpecification(
        world_source=KitchenEnvironment(),
        robots=[
            RobotSpecification(
                semantic_annotation_type=HSRB,
                odometry_T_robot_start=HomogeneousTransformationMatrix.from_xyz_rpy(
                    x=1.6, y=2.0
                ),
            )
        ],
    ).create_world()
    [robot] = world.get_semantic_annotations_by_type(HSRB)
    return robot


@pytest.fixture
def kitchen(hsr_in_the_living_room: HSRB) -> Room:
    """
    The kitchen of the robot's world, a room other than the one the robot stands in.
    """
    return hsr_in_the_living_room._world.get_semantic_annotation_by_name("kitchen")


def middle_of(room: Room) -> Point3:
    """
    :return: The middle of the room's floor, in the frame of the world.
    """
    world = room._world
    middle = (
        room.floor.root.collision.as_bounding_box_collection_in_frame(world.root)
        .bounding_box()
        .center
    )
    return Point3(float(middle.x), float(middle.y), 0.0, reference_frame=world.root)


def drive_of(search: SearchRoomForHumansAction) -> PathPlanningNavigateAction:
    """
    :return: The drive the expanded search begins with.
    """
    drive = search.nodes[0]
    assert isinstance(drive, PathPlanningNavigateAction)
    return drive


def turns_of(search: SearchRoomForHumansAction) -> list[NavigateAction]:
    """
    :return: The turns of the expanded search, in order.
    """
    return [node for node in search.nodes if isinstance(node, NavigateAction)]


def headings_of(search: SearchRoomForHumansAction) -> list[float]:
    """
    :return: The heading of each turn of the expanded search, in order, in radians.
    """
    return [float(turn.planar_goal_pose.yaw) for turn in turns_of(search)]


def queries_of(search: SearchRoomForHumansAction) -> list[RoboKudoQueryTask]:
    """
    :return: The queries the expanded search asks, in order.
    """
    return [
        alternative
        for node in search.nodes
        if isinstance(node, TryInOrder)
        for alternative in node.nodes
        if isinstance(alternative, RoboKudoQueryTask)
    ]


# %% driving to the middle


def test_a_human_search_drives_first_to_the_middle_of_the_room(
    hsr_in_the_living_room: HSRB, kitchen: Room
) -> None:
    """
    The middle of the kitchen is free, so the search drives right there from the living
    room before it looks around.
    """
    search = SearchRoomForHumansAction(room=kitchen)

    expand(search, robot_extensions(hsr_in_the_living_room))

    goal = drive_of(search).planar_goal_pose
    middle = middle_of(kitchen)
    np.testing.assert_allclose(
        [float(goal.x), float(goal.y)], [float(middle.x), float(middle.y)], atol=1e-6
    )
    assert goal.reference_frame is kitchen._world.root


def test_a_human_search_stands_where_its_base_fits_nearest_the_middle(
    hsr_in_the_living_room: HSRB, kitchen: Room
) -> None:
    """
    Where something stands in the middle of the room, the search drives to the free
    place nearest to it instead.
    """
    world = kitchen._world
    middle = middle_of(kitchen)
    BodySpecification.box(
        "obstacle_in_the_middle",
        Scale(0.6, 0.6, 0.8),
        parent_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(
            x=float(middle.x), y=float(middle.y), z=0.4
        ),
    ).spawn(world)
    search = SearchRoomForHumansAction(room=kitchen)

    expand(search, robot_extensions(hsr_in_the_living_room))

    goal = drive_of(search).planar_goal_pose
    free_space = kitchen.floor.navigable_space(
        robot=hsr_in_the_living_room, margin=search.obstacle_clearance
    )
    nearest = world.transform(free_space.nearest_free_point(point=middle), world.root)
    assert not free_space.is_free(point=middle)
    np.testing.assert_allclose(
        [float(goal.x), float(goal.y)], [float(nearest.x), float(nearest.y)], atol=1e-6
    )


# %% turning around


def test_a_human_search_turns_on_the_spot_it_drove_to(
    hsr_in_the_living_room: HSRB, kitchen: Room
) -> None:
    """
    The robot only turns after the drive, it does not move away from where it stands.
    """
    search = SearchRoomForHumansAction(room=kitchen)

    expand(search, robot_extensions(hsr_in_the_living_room))

    goal = drive_of(search).planar_goal_pose
    for turn in turns_of(search):
        np.testing.assert_allclose(
            [float(turn.planar_goal_pose.x), float(turn.planar_goal_pose.y)],
            [float(goal.x), float(goal.y)],
        )
        assert turn.planar_goal_pose.reference_frame is kitchen._world.root


@pytest.mark.parametrize("heading_step", [math.radians(10), math.radians(50)])
def test_a_human_search_turns_once_around_in_equal_steps_no_larger_than_its_heading_step(
    hsr_in_the_living_room: HSRB, kitchen: Room, heading_step: float
) -> None:
    """
    The robot turns through the whole circle and ends facing where it started; a heading
    step the circle is no whole multiple of is narrowed until it is.
    """
    search = SearchRoomForHumansAction(
        room=kitchen, query=None, heading_step=heading_step
    )

    expand(search, robot_extensions(hsr_in_the_living_room))

    steps = np.diff([0.0, *headings_of(search)])
    assert headings_of(search)[-1] == pytest.approx(2 * math.pi)
    np.testing.assert_allclose(steps, steps[0])
    assert steps[0] <= heading_step


def test_a_human_search_turns_by_less_than_the_head_camera_sees_at_once(
    hsr_in_the_living_room: HSRB, kitchen: Room
) -> None:
    """
    By default each view shares part of the scene with the view before it, so that a
    tracker follows a person from one view into the next.
    """
    [xtion] = kitchen._world.get_semantic_annotations_by_type(HSRBHeadRGBDCamera)
    search = SearchRoomForHumansAction(room=kitchen, query=None)

    expand(search, robot_extensions(hsr_in_the_living_room))

    steps = np.diff([0.0, *headings_of(search)])
    assert max(steps) < xtion.field_of_view.horizontal_angle


# %% asking at every heading


def test_a_human_search_asks_its_query_after_every_turn(
    hsr_in_the_living_room: HSRB, kitchen: Room
) -> None:
    """
    Every view is asked about, so a human anywhere around the robot is seen.
    """
    query = RoboKudoQuery(object_type="human", attributes=["waving"])
    search = SearchRoomForHumansAction(room=kitchen, query=query)

    expand(search, robot_extensions(hsr_in_the_living_room))

    turn_positions = [
        index
        for index, node in enumerate(search.nodes)
        if isinstance(node, NavigateAction)
    ]
    query_positions = [
        index for index, node in enumerate(search.nodes) if isinstance(node, TryInOrder)
    ]
    assert len(query_positions) == len(turn_positions)
    assert all(
        turn < asked < next_turn
        for turn, asked, next_turn in zip(
            turn_positions, query_positions, [*turn_positions[1:], len(search.nodes)]
        )
    )
    assert all(task.query == query for task in queries_of(search))


def test_a_human_search_without_a_query_only_looks_around(
    hsr_in_the_living_room: HSRB, kitchen: Room
) -> None:
    """
    Without a query the search still drives and turns, but asks nobody.
    """
    search = SearchRoomForHumansAction(room=kitchen, query=None)

    expand(search, robot_extensions(hsr_in_the_living_room))

    assert queries_of(search) == []
    assert headings_of(search)[-1] == pytest.approx(2 * math.pi)
