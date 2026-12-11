"""
Tests for the analysis engine that follows humans from image to image and remembers
them.
"""

from __future__ import annotations

# %% imports
import pytest
from typing_extensions import TYPE_CHECKING, Any

from robokudo.annotators.cluster_position import ClusterPositionAnnotator
from robokudo.annotators.gpsr.belief_state import BeliefStateAnnotator
from robokudo.annotators.gpsr.belief_state_lookup_annotator import (
    BeliefStateLookupAnnotator,
)
from robokudo.annotators.gpsr.query_answers import GenerateHumanResult, QueryType
from robokudo.annotators.human_and_pose import HumanAndPoseAnnotator, Tracker
from robokudo.descriptors.analysis_engines.human_tracking import AnalysisEngine

from ._gpsr_routing import gpsr_query, scheduler_of

if TYPE_CHECKING:
    from py_trees.behaviour import Behaviour
    from rclpy.node import Node


# %% routes of the engine


def route_of(route: QueryType) -> Behaviour:
    """
    :param route: The type of the queries taking the route.
    :return: The subtree the engine runs for a query taking the route.
    """
    return scheduler_of(AnalysisEngine().implementation()).tasks[route]


def annotator_types_in(route: QueryType) -> list[type]:
    """
    :param route: The type of the queries taking the route.
    :return: The types of the behaviours the route runs, in the order it runs them.
    """
    return [type(behaviour) for behaviour in route_of(route).children]


def only_behaviour_of_type(route: QueryType, behaviour_type: type) -> Any:
    """
    :param route: The type of the queries taking the route.
    :param behaviour_type: The type of the behaviour to find.
    :return: The one behaviour of the given type the route runs.
    """
    (behaviour,) = [
        behaviour
        for behaviour in route_of(route).iterate()
        if isinstance(behaviour, behaviour_type)
    ]
    return behaviour


# %% query routing


@pytest.mark.parametrize(
    ("query_settings", "expected_route"),
    [
        ({"object_type": QueryType.HUMAN}, QueryType.HUMAN),
        (
            {"object_type": QueryType.RECALL, "description": [QueryType.HUMAN]},
            QueryType.RECALL,
        ),
        ({"object_type": QueryType.RECALL}, QueryType.RECALL),
        ({"object_type": QueryType.HUMAN, "attribute": ["waving"]}, None),
        ({"object_type": QueryType.HUMAN, "location": "kitchen"}, None),
        ({"object_type": QueryType.HUMAN, "description": ["Anna"]}, None),
        ({"object_type": QueryType.HUMAN, "color": ["red"]}, None),
        ({"object_type": QueryType.OBJECT}, None),
    ],
)
def test_only_plain_human_and_recall_queries_have_a_route(
    node: Node,
    query_settings: dict[str, Any],
    expected_route: QueryType | None,
) -> None:
    """
    A human query without further conditions detects humans, a recall query answers from
    memory; the engine answers no other query.
    """
    scheduler = scheduler_of(AnalysisEngine().implementation())

    assert scheduler.filter_fn(gpsr_query(**query_settings)) == expected_route


# %% detecting humans


def test_detected_persons_are_located_then_remembered_then_answered(
    node: Node,
) -> None:
    """
    Every detected person gets its position before it is remembered, and the answer
    holds what was remembered.
    """
    assert annotator_types_in(QueryType.HUMAN) == [
        HumanAndPoseAnnotator,
        ClusterPositionAnnotator,
        BeliefStateAnnotator,
        GenerateHumanResult,
    ]


def test_detected_persons_are_followed_with_a_turning_camera_and_located_by_depth(
    node: Node,
) -> None:
    """
    The robot turns while it looks for humans, so BoT-SORT follows the persons, as it
    makes up for the motion of the camera; the depth image locates them in the world.
    """
    detector = only_behaviour_of_type(QueryType.HUMAN, HumanAndPoseAnnotator)

    assert detector.descriptor.parameters.tracker == Tracker.BOT_SORT
    assert detector.descriptor.parameters.global_with_depth is True


def test_persons_are_remembered_for_a_whole_search_and_matched_within_their_spread(
    node: Node,
) -> None:
    """
    A person seen at the start of a search is still remembered once the robot has looked
    all around.

    Its seen position spreads by up to about 0.4 m from view to view, so a person found
    again under a new number is matched within more than that.
    """
    memory = only_behaviour_of_type(QueryType.HUMAN, BeliefStateAnnotator)

    assert memory.person_delete_after == AnalysisEngine.person_memory_seconds
    assert memory.match_distance == AnalysisEngine.person_match_distance
    assert memory.match_distance > BeliefStateAnnotator().match_distance


# %% recalling humans


def test_recalling_answers_from_memory_without_detecting(node: Node) -> None:
    """
    A recall query answers from what the engine remembers; its image is no image the
    tracker follows the persons through.
    """
    assert annotator_types_in(QueryType.RECALL) == [BeliefStateLookupAnnotator]
