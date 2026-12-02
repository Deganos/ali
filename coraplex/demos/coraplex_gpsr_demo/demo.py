"""
The GPSR demonstration: the HSR, simulated or real, carries out a spoken command in a
kitchen, following the plans a language model writes for it.
"""

from __future__ import annotations

# %% Imports
import json
import logging
import sys
import threading
import weakref
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum
from pathlib import Path

import coraplex
import mujoco
import numpy
from coraplex.robot_plans.actions.core.talking import TalkingAction
from coraplex.robot_plans.generated_commands import (
    ActionMapper,
    DetectedObjectType,
    GeneratedCommand,
    InstructionGiver,
    PersonDetection,
)
from cramspeech.inference.plan_model import PlanModel
from cramspeech.microphone import Microphone
from cramspeech.speech_recognizer import SpeechRecognizer
from cramspeech.transcription import WhisperTranscriber
from coraplex.demonstrations import RobotDemonstration
from coraplex.perception import RoboKudoQuery
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import (
    PhysicallySimulatedPlanExecutor,
    PlanExecutor,
    RealRobotPlanExecutor,
)
from coraplex.plans.plan_transformation import PlanRewriting
from coraplex.robot_plans.plan_transformations import DetectWithRoboKudo
from coraplex.robot_plans.transformation_by_room import RoomVisitPlanner
from cramph.composites import Sequence
from cramph.context import ContextExtension, StatechartContext
from cramph.executor import ExecutorExtension
from giskardpy.motion_control import MotionControl
from cramph.statechart import Statechart
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.path_enumeration import PathEnumeration
from robokudo.analysis_engine_process import AnalysisEngineModule, AnalysisEngineProcess
from robokudo.io.simulated_camera import RoboKudoSimulatedPerception
from typing_extensions import Any, Self
from semantic_digital_twin.adapters.multi_sim import (
    ContactCategories,
    MujocoGeom,
    MujocoSim,
    MujocoSynchronizer,
)
from semantic_digital_twin.adapters.package_resolver import SearchPathFileResolver
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.collision_checking.gripped_object_rules import (
    AllowCollisionWithGrippedObjects,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Cereal,
    Cup,
    Floor,
    Human,
    Milk,
    Room,
    Spoon,
)
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.contact import ContactParameters
from semantic_digital_twin.world_description.world_entity import Body

# %% Scene vocabulary


class SceneName(StrEnum):
    """The names of the scene's parts, as the kitchen and the generated command
    call them."""

    COUNTER_TOP = "counter_top"
    """The counter top the milk stands on."""

    OVEN_TOWER = "oven_tower"
    """The oven tower on one side of the kitchen window."""

    SIDEBOARD = "sideboard"
    """The top of the kitchen island, which the spoon lies on."""

    COFFEE_TABLE = "coffee_table"
    """The table in the living room, which the bowl stands on."""

    COOKING_TABLE = "cooking_table"
    """The table in the bedroom, which the cup stands on."""

    DINING_TABLE = "dining_table"
    """The table in the office, which the cereal stands on."""

    KITCHEN = "kitchen"
    """The kitchen, whose floor the person stands on."""

    LIVING_ROOM = "living_room"
    """The living room, whose floor another person stands on."""

    MILK = "milk"
    """The milk carton the robot can pick up."""

    CEREAL = "cereal"
    """The cereal box in the office."""

    BOWL = "bowl"
    """The bowl in the living room."""

    CUP = "cup"
    """The cup in the bedroom."""

    SPOON = "spoon"
    """The spoon in the kitchen."""

    PERSON = "person"
    """The person in the kitchen the robot can find."""

    HUMAN = "human"
    """The body of the person in the kitchen."""

    LIVING_ROOM_PERSON = "living_room_person"
    """The person in the living room the robot can find."""

    LIVING_ROOM_HUMAN = "living_room_human"
    """The body of the person in the living room."""


class SceneFile(PathEnumeration):
    """The files the added objects are built from, under the coraplex
    resources."""

    OBJECTS = Path(coraplex.__file__).resolve().parents[2] / "resources" / "objects"
    """The directory of the object models."""

    MILK = OBJECTS / "milk.stl"
    """The mesh of the milk carton."""

    CEREAL = OBJECTS / "breakfast_cereal.stl"
    """The mesh of the cereal box."""

    BOWL = OBJECTS / "bowl.stl"
    """The mesh of the bowl."""

    CUP = OBJECTS / "jeroen_cup.stl"
    """The mesh of the cup."""

    SPOON = OBJECTS / "spoon.stl"
    """The mesh of the spoon."""

    HUMAN = OBJECTS / "human" / "human.urdf"
    """The rigid human model, whose meshes lie beside it."""


# %% Placed objects


@dataclass(kw_only=True)
class PlacedObject:
    """
    An object that stands on a piece of furniture, free to be picked up.
    """

    object_name: SceneName
    """
    The name of the object and of its body.
    """

    annotation_type: type[HasRootBody]
    """
    The kind of the object, which is one RoboKudo's object detection can report.
    """

    mesh_file: SceneFile
    """
    The mesh the object is built from.
    """

    surface_name: SceneName
    """
    The body the object stands on.
    """

    offset_x: float = 0.0
    """
    How far from the middle of the surface the object stands along the x-axis of the
    world, in m.
    """

    offset_y: float = 0.0
    """
    How far from the middle of the surface the object stands along the y-axis of the
    world, in m.
    """


# %% Simulation


class OncePerCallSyncedMujocoSim(MujocoSim):
    """
    A MuJoCo simulation that copies its state into the world once per call of
    :meth:`step_simulation`.
    """

    def step_simulation(self, duration: timedelta) -> None:
        """Differs from :meth:`MujocoSim.step_simulation` in copying the
        physics back into the world only after the last physics step of the
        call."""
        physics_step = timedelta(seconds=self.simulator.step_size)
        number_of_steps = round(duration / physics_step)
        if number_of_steps == 0:
            super().step_simulation(duration)
            return
        previous_sync_rate = self.synchronizer.sync_rate_hz
        self.synchronizer.sync_rate_hz = 0
        super().step_simulation(physics_step * (number_of_steps - 1))
        self.synchronizer.sync_rate_hz = MujocoSynchronizer.UNTHROTTLED_SYNC_RATE_HZ
        super().step_simulation(physics_step)
        self.synchronizer.sync_rate_hz = previous_sync_rate


@dataclass
class PhysicallySimulatedGraspingPlanExecutor(PhysicallySimulatedPlanExecutor):
    """
    A physically simulated executor that still counts the robot as at rest while its
    fingers press on an object they hold by friction.
    """

    speed_at_rest: float = field(default=0.05, kw_only=True)
    """
    The fastest a degree of freedom may move for the robot to count as at rest; fingers
    pressing on a held carton keep moving at about 0.04.
    """

    def default_executor_extensions(self) -> list[ExecutorExtension]:
        """
        Differs from
        :meth:`~coraplex.plans.executors.PhysicallySimulatedPlanExecutor.default_executor_extensions`
        in counting the robot as at rest up to :attr:`speed_at_rest`.
        """
        extensions = super().default_executor_extensions()
        for extension in extensions:
            if isinstance(extension, MotionControl):
                extension.speed_at_rest = self.speed_at_rest
        return extensions


# %% Perception


@dataclass(kw_only=True)
class SharedRoboKudoSimulatedPerception(RoboKudoSimulatedPerception):
    """
    A :class:`~robokudo.io.simulated_camera.RoboKudoSimulatedPerception` that every copy
    of the plan's context shares, so a statement trial on a copy of the world captures
    frames through the running camera and analysis engine.
    """

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        """
        :return: This perception itself: its running analysis engine, camera publisher
            and simulation cannot be copied.
        """
        return self


# %% Demonstration


@dataclass(kw_only=True)
class GeneratedCommandDemonstration(RobotDemonstration):
    """
    The robot carries out the actions mapped from the generated command of
    :attr:`json_plan`, in the kitchen of
    :class:`~semantic_digital_twin.predefined_maps.kitchen_environment.KitchenEnvironment`
    with rooms of their kind, a milk carton on its counter top, the
    :attr:`placed_objects` on its furniture, and a person each at its kitchen window and
    in its living room.
    """

    used_robot: type[AbstractRobot] = HSRB
    """The HSR, whose head camera the perception looks through."""

    ros_node_name: str = "gpsr_generated_command_demo"
    """The name of the ROS node of this demonstration."""

    executor_type: type[PlanExecutor] = PhysicallySimulatedGraspingPlanExecutor
    """
    Runs the plan in MuJoCo, counting fingers that press on the milk as at rest, unless
    it is :class:`~coraplex.plans.executors.RealRobotPlanExecutor`, which drives the real
    HSR.
    """

    collision_avoidance: bool = True
    """Whether the robot's motions keep clear of the furniture."""

    scene_joints_movable: bool = False
    """Whether the kitchen's doors and drawers move; fixed, they simulate faster."""

    robot_start: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(x=0.8)
    )
    """Where the simulated HSR starts: on the kitchen floor, facing into the kitchen,
    far enough from the wall behind it for the drives of the plan to leave from."""

    kitchen_environment: KitchenEnvironment = field(default_factory=KitchenEnvironment)
    """The kitchen the scene is built from, whose measurements place the
    person."""

    person_distance_to_window: float = 0.25
    """The gap between the person's back and the front edge of the window sill,
    in m."""

    living_room_person_x: float = 0.6
    """Where the person in the living room stands along the x-axis of the world,
    in m."""

    living_room_person_y: float = 2.9
    """Where the person in the living room stands along the y-axis of the world,
    in m."""

    placed_objects: list[PlacedObject] = field(
        default_factory=lambda: [
            PlacedObject(
                object_name=SceneName.SPOON,
                annotation_type=Spoon,
                mesh_file=SceneFile.SPOON,
                surface_name=SceneName.SIDEBOARD,
                offset_y=-0.25,
            ),
            PlacedObject(
                object_name=SceneName.BOWL,
                annotation_type=Bowl,
                mesh_file=SceneFile.BOWL,
                surface_name=SceneName.COFFEE_TABLE,
            ),
            PlacedObject(
                object_name=SceneName.CUP,
                annotation_type=Cup,
                mesh_file=SceneFile.CUP,
                surface_name=SceneName.COOKING_TABLE,
                offset_x=-0.5,
                offset_y=-0.2,
            ),
            PlacedObject(
                object_name=SceneName.CEREAL,
                annotation_type=Cereal,
                mesh_file=SceneFile.CEREAL,
                surface_name=SceneName.DINING_TABLE,
                offset_x=0.2,
            ),
        ]
    )
    """The objects on the furniture besides the milk."""

    instruction_giver_name: SceneName = SceneName.PERSON
    """The person who gives the instruction, whom ``me`` in the instruction and its
    plans refers to."""

    friction_cone: mujoco.mjtCone = mujoco.mjtCone.mjCONE_ELLIPTIC
    """The friction cone the contacts use; the elliptic cone keeps a held
    carton from creeping between the fingers."""

    impedance_ratio: float = 10.0
    """How much harder sliding is than pressing in, as MuJoCo recommends for
    grasping with an elliptic cone."""

    no_slip_iterations: int = 10
    """Passes spent removing the slip soft contacts leave, so a held carton
    stays where the fingers hold it."""

    analysis_engine: AnalysisEngineProcess | None = None
    """The RoboKudo pipeline the plan asks to detect people, or, if it runs
    :attr:`~robokudo.analysis_engine_process.AnalysisEngineModule.OBJECT_DETECTION`,
    the objects its searches look for; ``None`` to find both without perception. A
    physically simulated run perceives through :attr:`simulated_perception`, which
    looks through the simulated head camera."""

    query: RoboKudoQuery = field(
        default_factory=lambda: RoboKudoQuery(object_type=DetectedObjectType.HUMAN)
    )
    """What the plan asks :attr:`analysis_engine` once the robot faces the person."""

    started_perception: AnalysisEngineProcess | None = field(init=False, default=None)
    """
    :attr:`analysis_engine` while it runs on its own, looking through the real head
    camera; ``None`` outside such a run, in a physically simulated run or without
    perception.
    """

    json_plan: str
    """The plan JSON the plan model wrote for the command the robot carries out."""

    instruction: str
    """The instruction the human spoke, recorded via the NLP pipeline."""

    def __post_init__(self) -> None:
        """
        Let a physically simulated run perceive through the simulated head camera.
        """
        if (
            self.analysis_engine is not None
            and self.simulated_perception is None
            and issubclass(self.executor_type, PhysicallySimulatedPlanExecutor)
        ):
            self.simulated_perception = SharedRoboKudoSimulatedPerception(
                analysis_engine=self.analysis_engine
            )

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=self.kitchen_environment)

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(
            semantic_annotation_type=self.used_robot,
            odometry_T_robot_start=self.robot_start,
        )

    def build_simulated_world(self) -> World:
        """
        Differs from :meth:`RobotDemonstration.build_simulated_world` in
        :meth:`allow_touching_floors_and_gripped_objects`.
        """
        world = super().build_simulated_world()
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        self.allow_touching_floors_and_gripped_objects(robot=robot, world=world)
        return world

    @staticmethod
    def allow_touching_floors_and_gripped_objects(
        *, robot: AbstractRobot, world: World
    ) -> None:
        """
        Let collision avoidance allow the robot to touch the floors it stands on and
        whichever objects it grips, which only friction holds in the gripper.

        :param robot: The robot.
        :param world: The world holding the robot and the floors.
        """
        floor_bodies = [
            body
            for floor in world.get_semantic_annotations_by_type(Floor)
            for body in floor.bodies
        ]
        with world.modify_world():
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=robot.bodies_with_collision,
                    body_group_b=floor_bodies,
                )
            )
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionWithGrippedObjects(robot=robot)
            )

    def build_simulation(self, world: World) -> MujocoSim:
        """Differs from :meth:`RobotDemonstration.build_simulation` in contacts
        that let the gripper hold a carton, and in copying the physics into the
        world once per tick, see :class:`OncePerCallSyncedMujocoSim`."""
        return OncePerCallSyncedMujocoSim(
            world=world,
            headless=self.headless,
            cone=self.friction_cone,
            impratio=self.impedance_ratio,
            noslip_iterations=self.no_slip_iterations,
        )

    def is_scene_populated(self, world: World) -> bool:
        return world.is_kinematic_structure_entity_in_world_by_name(SceneName.MILK)

    def populate_scene(self, world: World) -> None:
        """Puts the milk on the counter top, the :attr:`placed_objects` on their
        furniture, a person in front of the kitchen window and then another one
        in the living room."""
        self.place_milk(world=world)
        for placed_object in self.placed_objects:
            self.place_object(placed_object=placed_object, world=world)
        self.place_person(world=world)
        self.place_living_room_person(world=world)

    def start_simulation(self, world: World) -> None:
        """Differs from :meth:`RobotDemonstration.start_simulation` in then
        starting :attr:`analysis_engine` as :attr:`started_perception` if no
        :attr:`simulated_perception` runs it."""
        super().start_simulation(world)
        if self.analysis_engine is None or self.simulated_perception is not None:
            return
        self.analysis_engine.start()
        self.started_perception = self.analysis_engine

    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        extensions: list[ContextExtension] = [
            RobotAccess(robot=robot),
            InstructionGiver(
                person=world.get_semantic_annotation_by_name(
                    self.instruction_giver_name
                )
            ),
        ]
        if self.analysis_engine is None:
            return extensions
        if (
            self.analysis_engine.analysis_engine
            == AnalysisEngineModule.OBJECT_DETECTION
        ):
            extensions.append(PlanRewriting(transformations=[DetectWithRoboKudo()]))
            return extensions
        extensions.append(PersonDetection(query=self.query))
        return extensions

    def tear_down(self) -> None:
        """
        Differs from :meth:`RobotDemonstration.tear_down` in first logging the error
        that ended the run, if any, then :meth:`wait_until_viewer_closed` and stopping
        :attr:`started_perception`, if any.
        """
        if sys.exc_info()[0] is not None:
            logging.getLogger(__name__).error(
                "The run failed; close the viewer, if it is open, to end it",
                exc_info=True,
            )
        self.wait_until_viewer_closed()
        if self.started_perception is not None:
            self.started_perception.stop()
            self.started_perception = None
        super().tear_down()

    def wait_until_viewer_closed(self) -> None:
        """
        Block until the MuJoCo viewer window is closed; return at once if there is
        none.
        """
        viewer_window = (
            None
            if self.headless or self.simulation is None
            else self.simulation.simulator.renderer._sim()
        )
        if viewer_window is None:
            return
        viewer_window_destroyed = threading.Event()
        weakref.finalize(viewer_window, viewer_window_destroyed.set)
        del viewer_window
        viewer_window_destroyed.wait()

    def build_statechart(self, context: StatechartContext) -> Statechart:
        """
        Perform the actions of every plan of the generated command, room visit by
        room visit, in the order
        :meth:`~coraplex.robot_plans.transformation_by_room.RoomVisitPlanner.transform_plan_by_rooms`
        orders them into, and log each action.
        """
        generated_command = GeneratedCommand.from_json(
            data=json.loads(self.json_plan),
            instruction=self.instruction,
            context=context,
        )
        logger = logging.getLogger(__name__)
        for plan in generated_command.plans:
            for planned_action in plan.actions:
                logger.info(
                    "%s | location: %s | object: %s | person: %s",
                    type(planned_action.action).__name__,
                    planned_action.location and planned_action.location.name,
                    planned_action.object_annotation
                    and planned_action.object_annotation.name,
                    planned_action.person and planned_action.person.name,
                )
        fallback_room_types = {
            type(room) for room in context.world.get_semantic_annotations_by_type(Room)
        }
        room_visits = RoomVisitPlanner().transform_plan_by_rooms(
            [
                plan.to_command(
                    instruction=generated_command.instruction,
                    fallback_room_types=fallback_room_types,
                )
                for plan in generated_command.plans
            ]
        )
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    action
                    for room_visit in room_visits
                    for action in room_visit.actions
                ]
            )
        )
        return statechart

    def place_milk(self, *, world: World) -> HasRootBody:
        """
        :param world: The kitchen.
        :return: A new milk carton standing on the counter top as close to its front edge as it
            can without overhanging, free to be picked up.
        """
        milk = self.place_object(
            placed_object=PlacedObject(
                object_name=SceneName.MILK,
                annotation_type=Milk,
                mesh_file=SceneFile.MILK,
                surface_name=SceneName.COUNTER_TOP,
            ),
            world=world,
        )
        self.slide_to_front_edge(
            body=milk.root,
            surface=world.get_body_by_name(SceneName.COUNTER_TOP),
            world=world,
        )
        return milk

    def place_object(self, *, placed_object: PlacedObject, world: World) -> HasRootBody:
        """
        :param placed_object: The object to place.
        :param world: The world holding the surface to place it on.
        :return: The new object standing upright on its surface.
        """
        annotation = SemanticAnnotationWithRootSpecification(
            name=placed_object.object_name,
            semantic_annotation_type=placed_object.annotation_type,
            root_specification=BodySpecification.mesh(
                placed_object.object_name,
                str(placed_object.mesh_file),
                connection_specification=Connection6DoFSpecification(),
            ),
        ).spawn(world)
        ContactParameters.create_for_grasped_object().apply_to([annotation.root])
        world_root_T_object = self.centred_standing_pose(
            body=annotation.root,
            surface=world.get_body_by_name(placed_object.surface_name),
            world=world,
        )
        world_root_T_object.x += placed_object.offset_x
        world_root_T_object.y += placed_object.offset_y
        annotation.root.parent_connection.origin = world_root_T_object
        return annotation

    def place_person(self, *, world: World) -> Human:
        """
        :param world: The kitchen.
        :return: A new human standing on the kitchen floor with their back to the
            window wall, :attr:`person_distance_to_window` in front of its sill and
            midway between the oven tower and the sideboard, facing into the kitchen.
        """
        human_world = self.create_human_world(body_name=SceneName.HUMAN)
        kitchen = world.get_semantic_annotation_by_name(SceneName.KITCHEN)
        window_wall = self.kitchen_environment.measurements.window_wall
        oven_tower_box = (
            world.get_body_by_name(SceneName.OVEN_TOWER)
            .collision.as_bounding_box_collection_in_frame(world.root)
            .bounding_box()
        )
        sideboard_box = (
            world.get_body_by_name(SceneName.SIDEBOARD)
            .collision.as_bounding_box_collection_in_frame(world.root)
            .bounding_box()
        )
        human_box = human_world.root.collision.as_bounding_box_collection_in_frame(
            human_world.root
        ).bounding_box()
        world_root_T_human = self.centred_standing_pose(
            body=human_world.root, surface=kitchen.floor.root, world=world
        )
        # The window wall closes the kitchen towards +x, so a yaw of pi turns the
        # human's back (their -x side) to it.
        return self.add_human(
            human_world=human_world,
            person_name=SceneName.PERSON,
            world_root_T_human=HomogeneousTransformationMatrix.from_xyz_rpy(
                x=window_wall.sill_front_x
                - self.person_distance_to_window
                + human_box.min_x,
                y=(oven_tower_box.max_y + sideboard_box.min_y) / 2,
                z=float(world_root_T_human.z),
                yaw=numpy.pi,
                reference_frame=world.root,
            ),
            world=world,
        )

    def place_living_room_person(self, *, world: World) -> Human:
        """
        :param world: The kitchen with its neighbouring rooms.
        :return: A new human standing on the living room floor at
            :attr:`living_room_person_x` and :attr:`living_room_person_y`, facing the
            middle of the room.
        """
        human_world = self.create_human_world(body_name=SceneName.LIVING_ROOM_HUMAN)
        living_room = world.get_semantic_annotation_by_name(SceneName.LIVING_ROOM)
        world_root_T_centre = self.centred_standing_pose(
            body=human_world.root, surface=living_room.floor.root, world=world
        )
        # A robot coming from the middle of the room, where it faces along the x-axis,
        # would stall on the exact half turn towards a human facing along that axis.
        world_root_T_human = HomogeneousTransformationMatrix.from_xyz_rpy(
            x=self.living_room_person_x,
            y=self.living_room_person_y,
            z=float(world_root_T_centre.z),
            yaw=numpy.arctan2(
                float(world_root_T_centre.y) - self.living_room_person_y,
                float(world_root_T_centre.x) - self.living_room_person_x,
            ),
            reference_frame=world.root,
        )
        return self.add_human(
            human_world=human_world,
            person_name=SceneName.LIVING_ROOM_PERSON,
            world_root_T_human=world_root_T_human,
            world=world,
        )

    @staticmethod
    def create_human_world(*, body_name: SceneName) -> World:
        """
        :param body_name: The name to give the body of the human.
        :return: A new world holding only the human model.
        """
        human_world = URDFParser.from_file(
            str(SceneFile.HUMAN),
            path_resolver=SearchPathFileResolver(
                root_directories=[str(SceneFile.HUMAN.parent)]
            ),
        ).create_world()
        with human_world.modify_world():
            human_world.root.name = PrefixedName(body_name)
        return human_world

    @staticmethod
    def add_human(
        *,
        human_world: World,
        person_name: SceneName,
        world_root_T_human: HomogeneousTransformationMatrix,
        world: World,
    ) -> Human:
        """
        :param human_world: The world holding only the human model, which is merged into
            ``world``.
        :param person_name: The name of the person.
        :param world_root_T_human: Where the human stands.
        :param world: The world to add the human to.
        :return: The new human, which nothing in the simulation collides with.
        """
        human_body = human_world.root
        world.merge_world(
            human_world,
            root_connection=FixedConnection(
                parent=world.root,
                child=human_body,
                parent_T_connection_expression=world_root_T_human,
            ),
        )
        for geometry in human_body.collision:
            geometry.add_simulator_property(
                MujocoGeom(
                    contact_type=ContactCategories.NONE,
                    contact_affinity=ContactCategories.NONE,
                )
            )
        person = Human(root=human_body, name=PrefixedName(person_name))
        with world.modify_world():
            world.add_semantic_annotation(person)
        return person

    @staticmethod
    def centred_standing_pose(
        *, body: Body, surface: Body, world: World
    ) -> HomogeneousTransformationMatrix:
        """
        :param body: The body to stand, in this world or still in a world of its own.
        :param surface: The body to stand it on, in ``world``.
        :param world: The world ``surface`` is in.
        :return: Where ``body`` stands upright in the middle of ``surface``, in the frame
            of the root of ``world``.
        """
        surface_box = surface.collision.as_bounding_box_collection_in_frame(
            world.root
        ).bounding_box()
        body_box = body.collision.as_bounding_box_collection_in_frame(
            body
        ).bounding_box()
        return HomogeneousTransformationMatrix.from_xyz_rpy(
            x=(surface_box.min_x + surface_box.max_x) / 2,
            y=(surface_box.min_y + surface_box.max_y) / 2,
            z=surface_box.max_z - body_box.min_z,
            reference_frame=world.root,
        )

    @staticmethod
    def slide_to_front_edge(*, body: Body, surface: Body, world: World) -> None:
        """Slide ``body``, standing on ``surface``, along the y-axis until its
        side is flush with the edge of ``surface`` facing the origin of the
        world, where the robot starts.

        :param body: The body to slide, attached to the world by a 6DoF
            connection.
        :param surface: The body it stands on.
        :param world: The world both are in.
        """
        surface_box = surface.collision.as_bounding_box_collection_in_frame(
            world.root
        ).bounding_box()
        body_box = body.collision.as_bounding_box_collection_in_frame(
            body
        ).bounding_box()
        world_root_T_body = body.parent_connection.origin
        front_edge_y = min(surface_box.min_y, surface_box.max_y, key=abs)
        if front_edge_y == surface_box.min_y:
            world_root_T_body.y = surface_box.min_y - body_box.min_y
        else:
            world_root_T_body.y = surface_box.max_y - body_box.max_y
        body.parent_connection.origin = world_root_T_body


@dataclass(kw_only=True)
class InstructionPointDemonstration(GeneratedCommandDemonstration):
    """
    The robot first drives to the instruction point in front of the instruction giver,
    offers its help, receives its instruction there and only then carries it out.
    """

    json_plan: str = field(init=False, default="")
    """The plan JSON :attr:`plan_model` wrote for :attr:`instruction`; empty
    until the robot received it."""

    instruction: str = field(init=False, default="")
    """The instruction received at the instruction point; empty before."""

    plan_model: PlanModel
    """The model that writes the plans for the instruction."""

    written_instruction: str | None = None
    """The instruction the robot receives at the instruction point, or ``None``
    to hear it through the microphone there."""

    listening_timeout: float = 30.0
    """How long to wait for the instruction to be spoken, in seconds."""

    offer_of_help: str = "How can I help you?"
    """What the robot says once it stands before the instruction giver, inviting
    the instruction."""

    def perform_plan(self, world: World) -> None:
        """Differs from :meth:`RobotDemonstration.perform_plan` in first driving
        to the instruction point and receiving the instruction there."""
        self.execute_statechart(world, self.build_drive_to_instruction_point)
        self.instruction = self.receive_instruction()
        self.json_plan = json.dumps(
            self.plan_model.write_plans(self.instruction).to_json()
        )
        logging.getLogger(__name__).info(
            "Generated plan for %r: %s", self.instruction, self.json_plan
        )
        super().perform_plan(world)

    @called_positionally
    def build_drive_to_instruction_point(
        self, context: StatechartContext
    ) -> Statechart:
        """
        :param context: The context the drive runs in.
        :return: Driving to the instruction point and offering help there.
        """
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ActionMapper(context=context).create_return_to_instruction_giver(),
                    TalkingAction(speaking_text=self.offer_of_help),
                ]
            )
        )
        return statechart

    def receive_instruction(self) -> str:
        """
        :return: :attr:`written_instruction`, or else what the microphone hears.
        """
        if self.written_instruction is not None:
            return self.written_instruction
        recognizer = SpeechRecognizer(
            microphone=Microphone(), transcriber=WhisperTranscriber()
        )
        logging.getLogger(__name__).info("Speak now")
        return recognizer.hear_next_utterance(timeout=self.listening_timeout).text


def main(
    uses_real_robot: bool = False,
    headless: bool = False,
    perceives: bool = True,
    analysis_engine_module: AnalysisEngineModule = AnalysisEngineModule.HUMAN_DETECTION,
    perception_startup_timeout: timedelta = timedelta(minutes=10),
    instruction: str | None = None,
    plan_model_path: Path = Path("/home/hanna/SUTURO_Master/nlp_llm/plan-q4.gguf"),
    listening_timeout: float = 30.0,
) -> World:
    """Run the demonstration, in which the robot receives its instruction at the
    instruction point.

    :param uses_real_robot: Whether the real HSR carries out the command, through the
        Giskard it runs, instead of the HSR simulated in MuJoCo.
    :param headless: Whether the physics runs without a viewer.
    :param perceives: Whether RoboKudo is started and asked to detect.
    :param analysis_engine_module: The RoboKudo pipeline started if it perceives:
        :attr:`AnalysisEngineModule.HUMAN_DETECTION` detects the person,
        :attr:`AnalysisEngineModule.OBJECT_DETECTION` the objects a search looks for.
    :param perception_startup_timeout: How long to wait for RoboKudo to start.
    :param instruction: The command the robot receives at the instruction point, or
        ``None`` to hear it through the microphone there.
    :param plan_model_path: The GGUF file of the model that writes the plans for the
        command.
    :param listening_timeout: How long to wait for the command to be spoken, in
        seconds.
    :return: The world the command was carried out in.
    """
    return InstructionPointDemonstration(
        headless=headless,
        plan_model=PlanModel(model_path=plan_model_path),
        written_instruction=instruction,
        listening_timeout=listening_timeout,
        executor_type=(
            RealRobotPlanExecutor
            if uses_real_robot
            else PhysicallySimulatedGraspingPlanExecutor
        ),
        analysis_engine=(
            AnalysisEngineProcess(
                analysis_engine=analysis_engine_module,
                shows_views=False,
                startup_timeout=perception_startup_timeout,
            )
            if perceives
            else None
        ),
    ).run()


if __name__ == "__main__":
    logging.getLogger(__name__).setLevel(logging.INFO)
    main()
