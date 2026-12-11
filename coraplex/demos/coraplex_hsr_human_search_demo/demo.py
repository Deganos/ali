"""
The HSR drives to the middle of the kitchen and turns once around there in small steps,
asking RoboKudo for humans after every step, then prints every person RoboKudo followed
and remembers. The viewer stays open until closed.

Run it from this folder::

    python demo.py
"""

# %% import
from __future__ import annotations

import json
import math
import threading
import weakref
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from coraplex.demonstrations import RobotDemonstration
from coraplex.perception import RoboKudoQuery, RoboKudoQuerying
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor, PlanExecutor
from coraplex.robot_plans.actions.composite.searching import SearchRoomForHumansAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.composites import Sequence
from cramph.context import ContextExtension, StatechartContext
from cramph.monitors import CountSimulationTimeSeconds
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from cramph.threaded_nodes import FunctionCall
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from robokudo.analysis_engine_process import AnalysisEngineModule, AnalysisEngineProcess
from robokudo.annotators.gpsr.query_answers import QueryType
from robokudo.io.simulated_camera import RoboKudoSimulatedPerception
from semantic_digital_twin.adapters.package_resolver import SearchPathFileResolver
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.predefined_maps.kitchen_environment import (
    KitchenEnvironment,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.semantic_annotations import Human
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection

# %% the scene


class SceneFile(PathEnumeration):
    """
    The files the scene is built from, under the coraplex resources.
    """

    HUMAN = (
        Path(__file__).resolve().parents[2]
        / "resources"
        / "objects"
        / "human"
        / "human.urdf"
    )
    """
    The rigid human, whose meshes lie beside it.
    """


class SceneHuman(StrEnum):
    """
    The humans of the scene, by the prefix of their names.
    """

    BY_THE_FRIDGE = "human_by_the_fridge"
    """The human at the end of the kitchen with the fridge."""

    BY_THE_OVEN = "human_by_the_oven"
    """The human at the end of the kitchen with the oven."""


# %% the demonstration


@dataclass(kw_only=True)
class HumanSearchDemonstration(RobotDemonstration):
    """
    The HSR parks its arm and searches a room for humans: it drives to the middle of the
    room and turns once around there in small steps, asking its simulated perception
    about the view after every step.
    """

    used_robot: type[AbstractRobot] = HSRB
    """
    The HSR used for the demonstration.
    """

    ros_node_name: str = "hsr_human_search_demo"
    """
    The ROS node publishing the simulated camera.
    """

    executor_type: type[PlanExecutor] = PhysicallySimulatedPlanExecutor
    """
    The executor that performs the plan in simulation.
    """

    room_name: str = "kitchen"
    """
    The name of the room to search.
    """

    search_obstacle_clearance: float = 0.25
    """
    How much further than its radius the base keeps away from obstacles on its way to
    and where it stands in the middle of the room it searches, in meters.
    """

    robot_start: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            x=1.6, y=2.0, yaw=-math.pi / 2
        )
    )
    """
    Where the HSR starts: in the living room, facing the kitchen.
    """

    human_poses: dict[SceneHuman, HomogeneousTransformationMatrix] = field(
        default_factory=lambda: {
            SceneHuman.BY_THE_FRIDGE: HomogeneousTransformationMatrix.from_xyz_rpy(
                x=0.3, y=-0.9
            ),
            SceneHuman.BY_THE_OVEN: HomogeneousTransformationMatrix.from_xyz_rpy(
                x=4.3, y=-0.9, yaw=math.pi
            ),
        }
    )
    """
    Where each human stands, relative to the world's root: at either end of the kitchen,
    facing its middle and out of the way from the living room to there.
    """

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=KitchenEnvironment())

    def robot_specification(self) -> RobotSpecification:
        """
        :return: The HSR at :attr:`robot_start`.
        """
        return RobotSpecification(
            semantic_annotation_type=self.used_robot,
            odometry_T_robot_start=self.robot_start,
        )

    @called_positionally
    def is_scene_populated(self, world: World) -> bool:
        return bool(world.get_semantic_annotations_by_type(Human))

    @called_positionally
    def populate_scene(self, world: World) -> None:
        """
        Stand every human of :attr:`human_poses` where it belongs.

        :param world: The world to add the humans to.
        """
        for human, root_T_human in self.human_poses.items():
            human_world = URDFParser.from_file(
                str(SceneFile.HUMAN),
                prefix=human,
                path_resolver=SearchPathFileResolver(
                    root_directories=[str(SceneFile.HUMAN.parent)]
                ),
            ).create_world()
            human_root_name = human_world.root.name
            world.merge_world(
                human_world,
                root_connection=FixedConnection(
                    parent=world.root,
                    child=human_world.root,
                    parent_T_connection_expression=root_T_human,
                ),
            )
            with world.modify_world():
                world.add_semantic_annotation(
                    Human(root=world.get_body_by_name(human_root_name))
                )

    @called_positionally
    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        return [
            RobotAccess(
                robot=world.get_semantic_annotations_by_type(self.used_robot)[0]
            )
        ]

    @called_positionally
    def build_statechart(self, context: StatechartContext) -> Statechart:
        robot = context.require_extension(extension_type=RobotAccess).robot
        search = SearchRoomForHumansAction(
            room=context.world.get_semantic_annotation_by_name(self.room_name),
            obstacle_clearance=self.search_obstacle_clearance,
        )
        if self.simulated_perception is None:
            search.query = None
        steps: list[StatechartNode] = [ParkArmsAction(arms=robot.all_arms), search]
        if self.simulated_perception is not None:
            # RoboKudo waits forever on a query that arrives before it finished the last
            steps.append(
                CountSimulationTimeSeconds(seconds=search.pause_at_each_heading)
            )
            steps.append(FunctionCall(function=self.print_remembered_persons))
        statechart = Statechart(context=context)
        statechart.add_node(node=Sequence(nodes=steps))
        return statechart

    def print_remembered_persons(self) -> None:
        """
        Print every person the perception pipeline remembers, with the position,
        orientation and status the pipeline keeps for it.
        """
        self.simulated_perception.capture_frame()
        recall = RoboKudoQuery(
            object_type=QueryType.RECALL, descriptions=[QueryType.HUMAN]
        )
        result = RoboKudoQuerying(ros_node=self.ros_node).send_query(
            requested=recall.to_object_designator()
        )
        print(
            "Remembered persons:\n"
            + json.dumps(json.loads(result.text_result), indent=2)
        )

    def tear_down(self) -> None:
        """
        Extend :meth:`~coraplex.demonstrations.RobotDemonstration.tear_down` by first
        waiting for the viewer to close.
        """
        viewer_window = (
            None
            if self.headless or self.simulation is None
            else self.simulation.simulator.renderer._sim()
        )
        if viewer_window is not None:
            viewer_window_destroyed = threading.Event()
            weakref.finalize(viewer_window, viewer_window_destroyed.set)
            del viewer_window
            viewer_window_destroyed.wait()
        super().tear_down()


def main(headless: bool = False, perceives: bool = True) -> World:
    """
    Run the demonstration.

    :param headless: Whether the physics runs without a viewer.
    :param perceives: Whether RoboKudo is started to follow and remember the humans.
    :return: The world the humans were placed in.
    """
    return HumanSearchDemonstration(
        headless=headless,
        simulated_perception=(
            RoboKudoSimulatedPerception(
                analysis_engine=AnalysisEngineProcess(
                    analysis_engine=AnalysisEngineModule.HUMAN_TRACKING
                )
            )
            if perceives
            else None
        ),
    ).run()


if __name__ == "__main__":
    main()
