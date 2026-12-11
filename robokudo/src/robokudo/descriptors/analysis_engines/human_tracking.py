"""
Follow humans from image to image with the HSR camera, remember where they are and
recall them.
"""

from __future__ import annotations

# %% imports
from krrood.patterns.classproperty import classproperty
from py_trees.composites import Sequence
from typing_extensions import TYPE_CHECKING

from robokudo.analysis_engine import AnalysisEngineInterface
from robokudo.annotators.cluster_position import ClusterPositionAnnotator
from robokudo.annotators.collection_reader import CollectionReaderAnnotator
from robokudo.annotators.gpsr.belief_state import BeliefStateAnnotator
from robokudo.annotators.gpsr.belief_state_lookup_annotator import (
    BeliefStateLookupAnnotator,
)
from robokudo.annotators.gpsr.query_answers import GenerateHumanResult, QueryType
from robokudo.annotators.human_and_pose import HumanAndPoseAnnotator, Tracker
from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.query import QueryAnnotator
from robokudo.descriptors.factories.cr_descriptor_factory import (
    CollectionReaderDescriptorFactory,
)
from robokudo.idioms import pipeline_init
from robokudo.pipeline import Pipeline
from robokudo.tree_components.query_based_task_scheduler import QueryBasedScheduler

if TYPE_CHECKING:
    from robokudo_msgs.action import Query


# %% analysis engine
class AnalysisEngine(AnalysisEngineInterface):
    """
    Follow humans through the images of human queries, remember where each of them is,
    and recall them on a recall query.
    """

    @classproperty
    def person_memory_seconds(cls) -> float:
        """
        How long a person not seen again stays remembered, in seconds: longer than the
        robot takes to look all around a room.
        """
        return 600.0

    @classproperty
    def person_match_distance(cls) -> float:
        """
        Up to how far apart, in meters, a person seen under a new track number is taken
        for a remembered person: beyond the spread of the positions seen of one person,
        and below the distance between two persons standing side by side.
        """
        return 0.5

    def name(self) -> str:
        """
        :return: The name of this analysis engine.
        """
        return "human_tracking"

    def implementation(self) -> Pipeline:
        """
        :return: The pipeline that reads the camera and answers the route a query
            selects.
        """

        def select_route(query: Query.Goal) -> QueryType | None:
            """
            :param query: The requested object and its properties.
            :return: The type of a recall query or of a human query without further
                conditions, which names its route; None for any other query.
            """
            if query.obj.type == QueryType.RECALL:
                return QueryType.RECALL
            has_conditions = (
                query.obj.attribute
                or query.obj.color
                or query.obj.description
                or query.obj.location
            )
            if query.obj.type != QueryType.HUMAN or has_conditions:
                return None
            return QueryType.HUMAN

        human_descriptor = HumanAndPoseAnnotator.Descriptor()
        human_descriptor.parameters.global_with_depth = True
        human_descriptor.parameters.tracker = Tracker.BOT_SORT
        detection = Sequence("Human tracking", memory=True)
        detection.add_children(
            [
                HumanAndPoseAnnotator(descriptor=human_descriptor),
                ClusterPositionAnnotator(),
                BeliefStateAnnotator(
                    match_distance=self.person_match_distance,
                    person_delete_after=self.person_memory_seconds,
                ),
                GenerateHumanResult(),
            ]
        )
        recall = Sequence("Human recall", memory=True)
        recall.add_child(BeliefStateLookupAnnotator())
        task_scheduling = Sequence("Task Scheduling", memory=True)
        task_scheduling.add_child(
            QueryBasedScheduler(
                tasks={QueryType.HUMAN: detection, QueryType.RECALL: recall},
                filter_fn=select_route,
            )
        )
        pipeline = Pipeline("HumanTracking")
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
