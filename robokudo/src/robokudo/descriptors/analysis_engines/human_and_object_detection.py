"""
Answer queries for humans and queries for the objects of a kind with one pipeline on the
HSR camera.
"""

from __future__ import annotations

# %% imports
from enum import StrEnum

from py_trees.composites import Sequence
from typing_extensions import TYPE_CHECKING

from robokudo.analysis_engine import AnalysisEngineInterface
from robokudo.annotators.collection_reader import CollectionReaderAnnotator
from robokudo.annotators.gpsr.query_answers import QueryType
from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.query import QueryAnnotator
from robokudo.descriptors.analysis_engines import human_detection, object_detection
from robokudo.descriptors.factories.cr_descriptor_factory import (
    CollectionReaderDescriptorFactory,
)
from robokudo.idioms import pipeline_init
from robokudo.pipeline import Pipeline
from robokudo.tree_components.query_based_task_scheduler import QueryBasedScheduler

if TYPE_CHECKING:
    from robokudo_msgs.action import Query


# %% query routes
class DetectionRoute(StrEnum):
    """
    What a query asks the pipeline to detect.
    """

    HUMAN = "human"
    """
    Humans, detected and answered as
    :mod:`~robokudo.descriptors.analysis_engines.human_detection` does.
    """

    OBJECT = "object"
    """
    The objects of the queried kind, detected and answered as
    :mod:`~robokudo.descriptors.analysis_engines.object_detection` does.
    """


# %% analysis engine
class AnalysisEngine(AnalysisEngineInterface):
    """
    Detect the humans a human query asks for, and the objects of the kind any other
    query names, so that one RoboKudo answers both.
    """

    def name(self) -> str:
        """
        :return: The name of this analysis engine.
        """
        return "human_and_object_detection"

    def implementation(self) -> Pipeline:
        """
        :return: The pipeline that reads the camera, then detects humans or objects as
            the query asks.
        """

        def select_route(query: Query.Goal) -> DetectionRoute:
            """
            :param query: The requested object.
            :return: The route that detects humans for a human query, else the one that
                detects objects of the queried kind.
            """
            if query.obj.type == QueryType.HUMAN:
                return DetectionRoute.HUMAN
            return DetectionRoute.OBJECT

        task_scheduling = Sequence("Task Scheduling", memory=True)
        task_scheduling.add_child(
            QueryBasedScheduler(
                tasks={
                    DetectionRoute.HUMAN: human_detection.AnalysisEngine().create_detection_subtree(),
                    DetectionRoute.OBJECT: object_detection.AnalysisEngine().create_detection_subtree(),
                },
                filter_fn=select_route,
            )
        )
        pipeline = Pipeline("HumanAndObjectDetection")
        pipeline.add_children(
            [
                pipeline_init(),
                QueryAnnotator(),
                CollectionReaderAnnotator(
                    descriptor=CollectionReaderDescriptorFactory.create_descriptor(
                        "hsr_ros2"
                    )
                ),
                ImagePreprocessorAnnotator(),
                task_scheduling,
            ]
        )
        return pipeline
