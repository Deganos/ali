"""
Tests for the analysis engine that detects the humans a human query asks for and the
objects of the kind any other query names.
"""

from __future__ import annotations

# %% imports
import pytest
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.gpsr.query_answers import QueryType
from robokudo.descriptors.analysis_engines import human_detection, object_detection
from robokudo.descriptors.analysis_engines.human_and_object_detection import (
    AnalysisEngine,
    DetectionRoute,
)

from .test_gpsr._gpsr_routing import gpsr_query, scheduler_of

if TYPE_CHECKING:
    from py_trees.behaviour import Behaviour
    from rclpy.node import Node

    from robokudo.tree_components.query_based_task_scheduler import (
        QueryBasedScheduler,
    )


# %% the engine, without loading the models


@pytest.fixture
def scheduler(node: Node, stubbed_open_vocabulary_models: None) -> QueryBasedScheduler:
    """
    The scheduler of the engine, which picks what to detect for every query, with stand-
    ins for the models of the object detection.
    """
    return scheduler_of(AnalysisEngine().implementation())


def behaviour_types_in(tree: Behaviour) -> list[type]:
    """
    :param tree: A subtree of a pipeline.
    :return: The types of the behaviours of the subtree, in the order it runs them.
    """
    return [type(behaviour) for behaviour in tree.iterate()]


# %% query routing


@pytest.mark.parametrize(
    ("kind", "expected_route"),
    [
        (QueryType.HUMAN, DetectionRoute.HUMAN),
        ("milk", DetectionRoute.OBJECT),
        ("saltcontainer", DetectionRoute.OBJECT),
    ],
)
def test_a_human_query_detects_humans_and_any_other_kind_detects_objects(
    scheduler: QueryBasedScheduler, kind: str, expected_route: DetectionRoute
) -> None:
    """
    A query for humans takes the route that detects humans; a query naming any other
    kind takes the route that detects objects of that kind.
    """
    assert scheduler.filter_fn(gpsr_query(kind)) == expected_route


# %% what each route runs


def test_humans_are_detected_and_answered_as_the_human_detection_engine_does(
    scheduler: QueryBasedScheduler,
) -> None:
    """
    The human route runs what the human detection engine runs after reading the camera.
    """
    assert behaviour_types_in(
        scheduler.tasks[DetectionRoute.HUMAN]
    ) == behaviour_types_in(human_detection.AnalysisEngine().create_detection_subtree())


def test_objects_are_detected_and_answered_as_the_object_detection_engine_does(
    scheduler: QueryBasedScheduler,
) -> None:
    """
    The object route runs what the object detection engine runs after reading the
    camera.
    """
    assert behaviour_types_in(
        scheduler.tasks[DetectionRoute.OBJECT]
    ) == behaviour_types_in(
        object_detection.AnalysisEngine().create_detection_subtree()
    )
