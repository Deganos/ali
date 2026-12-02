"""
Run the GPSR demonstration on the HSR in the kitchen lab.

Localize on ``apartment_master1``, start Giskard and the Toya text-to-speech node,
then run ``python real_demo.py`` from this directory. See the accompanying README.
"""

from __future__ import annotations

# %% imports

import time
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

from coraplex.datastructures.enums import SpeechTopic
from coraplex.exceptions import SpeechSubscriberMissing
from coraplex.locations.kitchen_lab import KitchenLabMap
from coraplex.plans.executors import PlanExecutor, RealRobotPlanExecutor
from coraplex.plans.plan_transformation import PlanTransformation
from coraplex.robot_plans.plan_transformations import (
    CloseFingersToObjectWidth,
    DetectWithRoboKudo,
)
from coraplex.robotiq_grippers import DriveRobotiqGrippersThroughTheirActionServers
from cramspeech.inference.plan_model import PlanModel
from demo import InstructionPointDemonstration
from krrood.patterns.called_positionally import called_positionally
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from robokudo.analysis_engine_process import AnalysisEngineModule, AnalysisEngineProcess
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from semantic_digital_twin.world import World

# %% real robot configuration


@dataclass(kw_only=True)
class ToyaPlanExecutor(RealRobotPlanExecutor):
    """
    Runs plans on Giskard with speech published to Toya's text-to-speech topic.
    """

    plan_adaptations: list[PlanTransformation] = field(
        default_factory=lambda: [
            DriveRobotiqGrippersThroughTheirActionServers(),
            CloseFingersToObjectWidth(),
            DetectWithRoboKudo(),
        ]
    )
    """
    Adaptations of real-robot motions and detection, leaving speech on its topic.
    """


@dataclass(kw_only=True)
class RealGPSRDemonstration(InstructionPointDemonstration):
    """
    Carries out the GPSR demonstration using the running HSR and its head camera.
    """

    executor_type: type[PlanExecutor] = ToyaPlanExecutor
    """
    The executor sending the demonstration's plans to Giskard.
    """

    map_T_scene: HomogeneousTransformationMatrix = field(
        default_factory=lambda: KitchenLabMap().scene_pose
    )
    """
    Placement of the kitchen model in the apartment master localization map.
    """

    analysis_engine: AnalysisEngineProcess = field(
        default_factory=lambda: AnalysisEngineProcess(
            analysis_engine=AnalysisEngineModule.OBJECT_DETECTION,
            shows_views=True,
            startup_timeout=timedelta(minutes=10),
        )
    )
    """
    RoboKudo detecting objects in images from the real camera.
    """

    speech_discovery_timeout: timedelta = timedelta(seconds=10)
    """
    How long ROS may take to discover the text-to-speech subscriber.
    """

    speech_discovery_interval: float = 0.1
    """
    Seconds between checks for the text-to-speech subscriber.
    """

    def build_scene(self) -> World:
        """
        Differs from :meth:`~coraplex.demonstrations.RobotDemonstration.build_scene` in
        preparing the floors' supporting surfaces before the scene is shared.
        """
        scene = super().build_scene()
        with scene.modify_world():
            for floor in scene.get_semantic_annotations_by_type(Floor):
                if floor.supporting_surface is None:
                    floor.calculate_supporting_surface()
        return scene

    def acquire_world(self) -> World:
        """
        Differs from :meth:`~coraplex.demonstrations.RobotDemonstration.acquire_world`
        in allowing the robot to touch floors and held objects.
        """
        world = super().acquire_world()
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        self.allow_touching_floors_and_gripped_objects(robot=robot, world=world)
        return world

    @called_positionally
    def start_simulation(self, world: World) -> None:
        """
        Differs from :meth:`~demo.GeneratedCommandDemonstration.start_simulation` in
        checking that the text-to-speech node is present before starting perception.
        """
        deadline = time.monotonic() + self.speech_discovery_timeout.total_seconds()
        while not self.ros_node.count_subscribers(SpeechTopic.TEXT_TO_SAY):
            if time.monotonic() >= deadline:
                raise SpeechSubscriberMissing(topic=SpeechTopic.TEXT_TO_SAY)
            time.sleep(self.speech_discovery_interval)
        super().start_simulation(world)


# %% entry point


def main(
    *,
    plan_model_path: Path = Path.home() / "Downloads" / "plan-q4.gguf",
    instruction: str | None = None,
) -> World:
    """
    :param plan_model_path: The GGUF model that translates instructions into plans.
    :param instruction: A written instruction, or ``None`` to listen at the microphone.
    :return: The real robot's world after carrying out the instruction.
    """
    return RealGPSRDemonstration(
        plan_model=PlanModel(model_path=plan_model_path),
        written_instruction=instruction,
    ).run()


if __name__ == "__main__":
    main()
