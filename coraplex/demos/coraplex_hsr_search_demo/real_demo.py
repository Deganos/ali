"""
The room search carried out by the real HSR, which starts RoboKudo itself and prints the
surface it finds the object on.

Localize the robot in the laser map ``apartment_master1`` and start Giskard
(``hsr_velocity``), then run it from this folder::

    python real_demo.py
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field
from datetime import timedelta

from coraplex.plans.executors import PlanExecutor, RealRobotPlanExecutor
from demo import SearchDemonstration
from krrood.patterns.called_positionally import called_positionally
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from robokudo.analysis_engine_process import AnalysisEngineModule, AnalysisEngineProcess
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from semantic_digital_twin.world import World

# %% the search on the real robot


@dataclass(kw_only=True)
class RealSearchDemonstration(SearchDemonstration):
    """
    The search on the real HSR, seeing through a RoboKudo it starts itself, without
    picking the object up.
    """

    executor_type: type[PlanExecutor] = RealRobotPlanExecutor
    """
    The executor sending the plan to the running Giskard.
    """

    map_T_scene: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            x=0.44, y=0.14, yaw=-0.058
        )
    )
    """
    Where the kitchen lies in the map frame of the laser map ``apartment_master1``, as
    fitted for the kitchen to sofa demo.
    """

    picks_up: bool = False
    """
    Whether the HSR picks the object up, which its real hand cannot do yet.
    """

    analysis_engine: AnalysisEngineProcess = field(
        default_factory=lambda: AnalysisEngineProcess(
            analysis_engine=AnalysisEngineModule.OBJECT_DETECTION,
            shows_views=False,
            startup_timeout=timedelta(minutes=10),
        )
    )
    """
    The RoboKudo pipeline detecting the object in the images of the head camera.
    """

    def build_scene(self) -> World:
        """
        Differs from :meth:`~coraplex.demonstrations.RobotDemonstration.build_scene` in
        deriving the supporting surface of every floor, which planning a drive would
        otherwise add to the world while Giskard moves the robot.
        """
        scene = super().build_scene()
        with scene.modify_world():
            for floor in scene.get_semantic_annotations_by_type(Floor):
                if floor.supporting_surface is None:
                    floor.calculate_supporting_surface()
        return scene

    @called_positionally
    def start_simulation(self, world: World) -> None:
        """
        Differs from
        :meth:`~coraplex.demonstrations.RobotDemonstration.start_simulation` in starting
        :attr:`analysis_engine` and waiting until it runs, as nothing is simulated on
        the real robot.
        """
        super().start_simulation(world)
        self.analysis_engine.start()

    def tear_down(self) -> None:
        """
        Differs from :meth:`~coraplex.demonstrations.RobotDemonstration.tear_down` in
        stopping :attr:`analysis_engine` first.
        """
        self.analysis_engine.stop()
        super().tear_down()


# %% running it


def main(object_name: str = "milk", room_name: str = "kitchen") -> World:
    """
    Run the search on the real HSR.

    :param object_name: The object to search for, as a person names it.
    :param room_name: The room to search, as a person names it.
    :return: The world the object was searched in.
    """
    return RealSearchDemonstration(object_name=object_name, room_name=room_name).run()


if __name__ == "__main__":
    main()
