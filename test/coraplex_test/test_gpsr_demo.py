"""
Tests for the scene and the simulation of the GPSR demonstration.
"""

from __future__ import annotations

# %% Imports
import importlib.util
import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
from typing_extensions import Iterator

from coraplex.demonstrations import RobotDemonstration
from coraplex.datastructures.enums import SpeechTopic
from coraplex.exceptions import SpeechSubscriberMissing
from coraplex.perception import CameraFrameCapture
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import RealRobotPlanExecutor
from coraplex.plans.plan_transformation import PlanRewriting
from coraplex.robot_plans.plan_transformations import DetectWithRoboKudo
from coraplex.robot_plans.robot_specific_plan_transformations import (
    SpeakThroughTheHSRVoice,
)
from coraplex.robot_plans.actions.core.talking import TalkingAction
from coraplex.robot_plans.generated_commands import (
    ActionMapper,
    ActionType,
    FindPersonAction,
    GeneratedCommand,
    InstructionGiver,
    PayloadKey,
    PersonDetection,
    WorldReferenceResolver,
)
from cramph.context import StatechartContext
from cramspeech.inference.plan_model import PlanModel
from robokudo.analysis_engine_process import AnalysisEngineModule, AnalysisEngineProcess
from robokudo.io.simulated_camera import RoboKudoSimulatedPerception
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Point2
from semantic_digital_twin.collision_checking.gripped_object_rules import (
    AllowCollisionWithGrippedObjects,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.reasoning.queries import (
    find_objects_in_room,
    find_the_room_of_an_object,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.mixins import IsPerceivable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Floor,
    Human,
    Kitchen,
    LivingRoom,
    Room,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body


# %% Fixtures


@pytest.fixture(scope="module")
def gpsr_real_demo(gpsr_demo: ModuleType) -> ModuleType:
    """
    The real GPSR entry point, using the same demonstration module as the tests.
    """
    folder = Path(__file__).parents[2] / "coraplex" / "demos" / "coraplex_gpsr_demo"
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "demo", gpsr_demo)
        specification = importlib.util.spec_from_file_location(
            "gpsr_real_demo", folder / "real_demo.py"
        )
        module = importlib.util.module_from_spec(specification)
        patch.setitem(sys.modules, specification.name, module)
        specification.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gpsr_demo() -> ModuleType:
    """
    The GPSR demonstration, loaded from its directory.
    """
    folder = Path(__file__).parents[2] / "coraplex" / "demos" / "coraplex_gpsr_demo"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(folder))
        specification = importlib.util.spec_from_file_location(
            "gpsr_demo", folder / "demo.py"
        )
        module = importlib.util.module_from_spec(specification)
        patch.setitem(sys.modules, specification.name, module)
        specification.loader.exec_module(module)
    return module


def test_real_gpsr_uses_object_detection_and_the_real_executor(
    gpsr_real_demo: ModuleType,
) -> None:
    """
    The real demonstration sends plans to Giskard and detects objects with RoboKudo.
    """
    demonstration = gpsr_real_demo.RealGPSRDemonstration(
        plan_model=PlanModel(model_path=Path("model.gguf"))
    )
    assert issubclass(demonstration.executor_type, RealRobotPlanExecutor)
    assert (
        demonstration.analysis_engine.analysis_engine
        == AnalysisEngineModule.OBJECT_DETECTION
    )


def test_real_gpsr_keeps_speech_on_the_toya_topic(gpsr_real_demo: ModuleType) -> None:
    """
    The real executor does not redirect the text-to-speech action to the HSR voice.
    """
    adaptations = gpsr_real_demo.ToyaPlanExecutor.__dataclass_fields__[
        "plan_adaptations"
    ].default_factory()
    assert not any(
        isinstance(adaptation, SpeakThroughTheHSRVoice) for adaptation in adaptations
    )


def test_real_gpsr_requires_a_speech_subscriber(
    gpsr_real_demo: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The demonstration stops before starting perception when Toya's speech node is
    absent.
    """
    node = Mock()
    node.count_subscribers.return_value = 0
    monkeypatch.setattr(RobotDemonstration, "ros_node", property(lambda self: node))
    demonstration = gpsr_real_demo.RealGPSRDemonstration(
        plan_model=PlanModel(model_path=Path("model.gguf")),
        speech_discovery_timeout=timedelta(),
    )
    with pytest.raises(SpeechSubscriberMissing):
        demonstration.start_simulation(World())
    node.count_subscribers.assert_called_once_with(SpeechTopic.TEXT_TO_SAY)


def test_real_gpsr_starts_perception_when_speech_is_available(
    gpsr_real_demo: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    analysis_engine: RecordingAnalysisEngine,
) -> None:
    """
    Once the speech subscriber is visible, the real camera's perception is started.
    """
    node = Mock()
    node.count_subscribers.return_value = 1
    monkeypatch.setattr(RobotDemonstration, "ros_node", property(lambda self: node))
    demonstration = gpsr_real_demo.RealGPSRDemonstration(
        plan_model=PlanModel(model_path=Path("model.gguf")),
        analysis_engine=analysis_engine,
    )
    demonstration.start_simulation(World())
    assert analysis_engine.starts == 1


@pytest.fixture
def falling_box_world() -> World:
    """
    A world whose only link is a 10 cm box hanging free one metre above the root.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName("root"))
        world.add_body(root)
        box = Body(name=PrefixedName("box"))
        geometry = ShapeCollection(
            [Box(scale=Scale(0.1, 0.1, 0.1))], reference_frame=box
        )
        box.collision, box.visual = geometry, geometry
        world.add_connection(
            Connection6DoF.create_with_dofs(
                world=world,
                parent=root,
                child=box,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=1.0, reference_frame=root
                ),
            )
        )
    return world


@pytest.fixture
def falling_box_simulation(
    gpsr_demo: ModuleType, falling_box_world: World
) -> Iterator[MujocoSim]:
    """
    A started, stepped and headless simulation of a box falling from one metre.
    """
    simulation = gpsr_demo.OncePerCallSyncedMujocoSim(
        world=falling_box_world, headless=True
    )
    simulation.start_stepped_simulation()
    yield simulation
    simulation.stop_simulation()


# %% Syncing once per call


def test_stepping_keeps_the_synchronizers_rate(
    falling_box_simulation: MujocoSim,
) -> None:
    """
    Stepping leaves the rate the synchronizer copies the physics into the world at as it
    was.
    """
    rate_before = 30.0
    falling_box_simulation.synchronizer.sync_rate_hz = rate_before

    falling_box_simulation.step_simulation(timedelta(milliseconds=100))

    assert falling_box_simulation.synchronizer.sync_rate_hz == rate_before


def test_stepping_shorter_than_half_a_physics_step_advances_no_time(
    falling_box_simulation: MujocoSim,
) -> None:
    """
    A duration that rounds to no physics step advances the simulation by none, as
    :meth:`MujocoSim.step_simulation` does.
    """
    step_size = falling_box_simulation.simulator.step_size
    time_before = falling_box_simulation.simulator.current_simulation_time

    falling_box_simulation.step_simulation(timedelta(seconds=step_size / 4))

    assert falling_box_simulation.simulator.current_simulation_time == time_before


def test_the_world_holds_the_physics_after_a_call(
    falling_box_simulation: MujocoSim, falling_box_world: World
) -> None:
    """
    After a call, the world holds where the physics moved the box to.
    """
    falling_box_simulation.step_simulation(timedelta(milliseconds=300))

    simulated_height = falling_box_simulation.simulator.get_body_position(
        body_name="box"
    ).result[2]
    world_height = float(falling_box_world.get_body_by_name("box").global_pose.z)
    assert world_height == pytest.approx(simulated_height)


# %% Setting up the demonstration


def test_demonstration_needs_a_plan(gpsr_demo: ModuleType) -> None:
    """
    A demonstration cannot be set up without the plan it carries out.
    """
    with pytest.raises(TypeError):
        gpsr_demo.GeneratedCommandDemonstration()


def test_demonstration_needs_the_spoken_instruction(gpsr_demo: ModuleType) -> None:
    """
    A demonstration cannot be set up without the instruction its plan was written for.
    """
    with pytest.raises(TypeError):
        gpsr_demo.GeneratedCommandDemonstration(json_plan='{"plans": []}')


# %% The scene of the demonstration


@pytest.fixture(scope="module")
def demonstration(gpsr_demo: ModuleType) -> RobotDemonstration:
    """
    The demonstration of a command without plans, run without a viewer or perception.
    """
    return gpsr_demo.GeneratedCommandDemonstration(
        json_plan='{"plans": []}', instruction="", headless=True
    )


@pytest.fixture(scope="module")
def demonstration_world(demonstration: RobotDemonstration) -> World:
    """
    The kitchen of the demonstration with the milk, the person and the HSR in it.
    """
    return demonstration.build_simulated_world()


def test_the_scene_is_specified_by_the_kitchen_of_the_demonstration(
    demonstration: RobotDemonstration,
) -> None:
    """
    The scene starts from the kitchen whose measurements place the person.
    """
    assert (
        demonstration.scene_specification().world_source
        is demonstration.kitchen_environment
    )


def test_simulated_robot_starts_on_free_kitchen_floor(
    demonstration_world: World,
) -> None:
    """
    The simulated robot starts where its first drive may leave from: on the kitchen
    floor, as far from the furniture as the drives of the plan keep it.
    """
    [robot] = demonstration_world.get_semantic_annotations_by_type(HSRB)
    [kitchen] = demonstration_world.get_semantic_annotations_by_type(Kitchen)
    free_space = kitchen.floor.navigable_space(
        robot=robot, margin=ActionMapper.obstacle_clearance
    )
    start = demonstration_world.transform(
        Point2.from_pose(robot.root.global_pose),
        free_space.search_space.reference_frame,
    )
    assert free_space.is_free(point=start)


def test_milk_stands_at_the_front_edge_of_the_counter_top(
    gpsr_demo: ModuleType,
    demonstration_world: World,
) -> None:
    """
    The milk stands on the counter top, flush with the edge nearer to the robot.
    """
    root = demonstration_world.root
    milk_box = (
        demonstration_world.get_body_by_name(gpsr_demo.SceneName.MILK)
        .collision.as_bounding_box_collection_in_frame(root)
        .bounding_box()
    )
    counter_box = (
        demonstration_world.get_body_by_name(gpsr_demo.SceneName.COUNTER_TOP)
        .collision.as_bounding_box_collection_in_frame(root)
        .bounding_box()
    )
    front_edge_y = min(counter_box.min_y, counter_box.max_y, key=abs)
    assert milk_box.min_z == pytest.approx(counter_box.max_z)
    assert front_edge_y in (
        pytest.approx(milk_box.min_y),
        pytest.approx(milk_box.max_y),
    )


def test_person_stands_with_their_back_at_the_distance_from_the_window_sill(
    gpsr_demo: ModuleType, demonstration: RobotDemonstration, demonstration_world: World
) -> None:
    """
    The person's back keeps :attr:`person_distance_to_window` from the window sill.
    """
    human_box = (
        demonstration_world.get_body_by_name(gpsr_demo.SceneName.HUMAN)
        .collision.as_bounding_box_collection_in_frame(demonstration_world.root)
        .bounding_box()
    )
    window_wall = demonstration.kitchen_environment.measurements.window_wall
    assert human_box.max_x == pytest.approx(
        window_wall.sill_front_x - demonstration.person_distance_to_window
    )


def test_the_person_is_a_human_named_as_the_command_names_them(
    gpsr_demo: ModuleType,
    demonstration_world: World,
) -> None:
    """
    The person is a human the command can name with ``"person"``.
    """
    person = demonstration_world.get_semantic_annotation_by_name(
        gpsr_demo.SceneName.PERSON
    )
    assert isinstance(person, Human)


def test_another_person_stands_in_the_living_room(
    gpsr_demo: ModuleType, demonstration_world: World
) -> None:
    """
    The only person in the living room is the one added there.
    """
    assert find_objects_in_room(
        object_type=Human, room_type=LivingRoom, world=demonstration_world
    ) == [
        demonstration_world.get_semantic_annotation_by_name(
            gpsr_demo.SceneName.LIVING_ROOM_PERSON
        )
    ]


def test_a_person_in_no_named_room_is_the_one_in_the_kitchen(
    gpsr_demo: ModuleType, demonstration_world: World
) -> None:
    """
    A command that names no room still leads to the person in the kitchen.
    """
    person = WorldReferenceResolver(world=demonstration_world).resolve_person(
        description=gpsr_demo.SceneName.PERSON, location=None
    )
    assert person is demonstration_world.get_semantic_annotation_by_name(
        gpsr_demo.SceneName.PERSON
    )


def test_asking_the_person_in_the_living_room_finds_them_there(
    gpsr_demo: ModuleType, demonstration: RobotDemonstration, demonstration_world: World
) -> None:
    """
    A plan that drives to the living room and then finds a person, the way the plan
    model writes it, finds the person in the living room.
    """
    context = StatechartContext.with_extensions(
        world=demonstration_world,
        extensions=demonstration.build_context_extensions(demonstration_world),
    )
    plan = [
        {PayloadKey.ACTION: ActionType.NAVIGATE, PayloadKey.LOCATION: "living room"},
        {PayloadKey.ACTION: ActionType.FIND, PayloadKey.PERSON: "person"},
    ]
    command = GeneratedCommand.from_json(
        data={PayloadKey.PLANS: [plan]},
        instruction="ask the person in the living room",
        context=context,
    )
    assert command.plans[0].actions[
        -1
    ].person is demonstration_world.get_semantic_annotation_by_name(
        gpsr_demo.SceneName.LIVING_ROOM_PERSON
    )


def test_the_person_in_the_living_room_touches_no_furniture(
    gpsr_demo: ModuleType, demonstration_world: World
) -> None:
    """
    Nothing but the floor reaches into the space the person in the living room takes up.
    """
    root = demonstration_world.root
    human = demonstration_world.get_body_by_name(gpsr_demo.SceneName.LIVING_ROOM_HUMAN)
    floors = {
        floor.root
        for floor in demonstration_world.get_semantic_annotations_by_type(Floor)
    }
    human_box = human.collision.as_bounding_box_collection_in_frame(root).bounding_box()
    touched = [
        body
        for body in demonstration_world.bodies_with_collision
        if body is not human
        and body not in floors
        and human_box.intersection_with(
            body.collision.as_bounding_box_collection_in_frame(root).bounding_box()
        )
        is not None
    ]
    assert touched == []


def test_every_room_holds_an_object(demonstration_world: World) -> None:
    """
    The objects are spread over every room.
    """
    rooms_with_objects = {
        type(find_the_room_of_an_object(graspable))
        for graspable in demonstration_world.get_semantic_annotations_by_type(
            IsPerceivable
        )
    }
    assert rooms_with_objects == {
        type(room)
        for room in demonstration_world.get_semantic_annotations_by_type(Room)
    }


def test_objects_are_perceivable_and_stand_on_their_surfaces(
    demonstration: RobotDemonstration, demonstration_world: World
) -> None:
    """
    Every placed object is of a perceivable kind and stands within its surface.
    """
    root = demonstration_world.root
    assert demonstration.placed_objects
    for placed_object in demonstration.placed_objects:
        annotation = demonstration_world.get_semantic_annotation_by_name(
            placed_object.object_name
        )
        assert type(annotation) is placed_object.annotation_type
        assert isinstance(annotation, IsPerceivable)
        object_box, surface_box = (
            body.collision.as_bounding_box_collection_in_frame(root).bounding_box()
            for body in (
                annotation.root,
                demonstration_world.get_body_by_name(placed_object.surface_name),
            )
        )
        assert object_box.min_z == pytest.approx(surface_box.max_z)
        assert surface_box.min_x <= object_box.min_x
        assert object_box.max_x <= surface_box.max_x
        assert surface_box.min_y <= object_box.min_y
        assert object_box.max_y <= surface_box.max_y


def test_objects_stay_where_they_are_in_the_simulation(
    demonstration: RobotDemonstration,
) -> None:
    """
    The scene can be simulated, and no placed object slides or falls off its surface.
    """
    world = demonstration.build_simulated_world()
    poses = {
        placed_object.object_name: world.get_body_by_name(
            placed_object.object_name
        ).global_pose
        for placed_object in demonstration.placed_objects
    }
    positions_before = {
        name: (float(pose.x), float(pose.y), float(pose.z))
        for name, pose in poses.items()
    }
    simulation = demonstration.build_simulation(world)
    simulation.start_stepped_simulation()
    simulation.step_simulation(timedelta(seconds=1))
    simulation.stop_simulation()

    for name, position_before in positions_before.items():
        pose = world.get_body_by_name(name).global_pose
        assert (float(pose.x), float(pose.y), float(pose.z)) == pytest.approx(
            position_before, abs=0.03
        )


def test_robot_keeps_clear_of_objects_it_does_not_grip(
    gpsr_demo: ModuleType, demonstration_world: World
) -> None:
    """
    No object is exempt from collision avoidance by its name: until the robot grips the
    milk, it keeps clear of it like of the counter top.
    """
    collision_manager = demonstration_world.collision_manager
    collision_manager.update_collision_matrix()
    bodies_kept_clear_of_milk, bodies_kept_clear_of_counter_top = (
        {
            checked_body
            for check in collision_manager.collision_matrix.collision_checks
            if body in check.bodies()
            for checked_body in check.bodies()
            if checked_body is not body
        }
        for body in (
            demonstration_world.get_body_by_name(gpsr_demo.SceneName.MILK),
            demonstration_world.get_body_by_name(gpsr_demo.SceneName.COUNTER_TOP),
        )
    )
    assert bodies_kept_clear_of_counter_top
    assert bodies_kept_clear_of_milk == bodies_kept_clear_of_counter_top


def test_robot_may_touch_whatever_object_it_grips(demonstration_world: World) -> None:
    """
    The demonstration lets the robot touch the objects it grips, whichever they are.
    """
    [robot] = demonstration_world.get_semantic_annotations_by_type(HSRB)
    assert (
        AllowCollisionWithGrippedObjects(robot=robot)
        in demonstration_world.collision_manager.ignore_collision_rules
    )


def test_context_without_perception_gives_the_plan_its_robot_and_instruction_giver(
    demonstration: RobotDemonstration, demonstration_world: World
) -> None:
    """
    Without perception, the plan's context only gives access to the robot and names the
    person whom ``me`` refers to.
    """
    [robot] = demonstration_world.get_semantic_annotations_by_type(HSRB)
    [robot_access, instruction_giver] = demonstration.build_context_extensions(
        demonstration_world
    )
    assert isinstance(robot_access, RobotAccess)
    assert robot_access.robot is robot
    assert isinstance(instruction_giver, InstructionGiver)
    assert (
        instruction_giver.person
        is demonstration_world.get_semantic_annotation_by_name(
            demonstration.instruction_giver_name
        )
    )


# %% Receiving the instruction


def test_robot_offers_its_help_once_it_stands_before_the_instruction_giver(
    gpsr_demo: ModuleType, demonstration_world: World
) -> None:
    """
    At the instruction point the robot first drives before the instruction giver and
    then asks how it can help, so the person speaks once the robot faces them.
    """
    demonstration = gpsr_demo.InstructionPointDemonstration(
        plan_model=PlanModel(model_path=Path("never_loaded.gguf")), headless=True
    )
    context = StatechartContext.with_extensions(
        world=demonstration_world,
        extensions=demonstration.build_context_extensions(demonstration_world),
    )
    [sequence] = demonstration.build_drive_to_instruction_point(context).top_level_nodes
    finding, offering_help = sequence.nodes
    assert isinstance(finding, FindPersonAction)
    assert finding.person is demonstration_world.get_semantic_annotation_by_name(
        demonstration.instruction_giver_name
    )
    assert isinstance(offering_help, TalkingAction)
    assert offering_help.speaking_text == demonstration.offer_of_help


# %% Perceiving on the real robot


@dataclass
class RecordingAnalysisEngine(AnalysisEngineProcess):
    """
    An analysis engine that records being started and stopped instead of running
    RoboKudo.
    """

    analysis_engine: str = "human_detection"
    """
    The pipeline RoboKudo would run.
    """

    starts: int = 0
    """
    How often the engine was started.
    """

    stops: int = 0
    """
    How often the engine was stopped.
    """

    def start(self, timeout: timedelta = timedelta(minutes=2)) -> None:
        self.starts += 1

    def stop(self) -> None:
        self.stops += 1


@pytest.fixture
def analysis_engine() -> RecordingAnalysisEngine:
    """
    A recording analysis engine, neither started nor stopped yet.
    """
    return RecordingAnalysisEngine()


@pytest.fixture
def real_robot_demonstration(
    gpsr_demo: ModuleType, analysis_engine: RecordingAnalysisEngine
) -> RobotDemonstration:
    """
    The demonstration of a command without plans on the real robot, with perception.
    """
    return gpsr_demo.GeneratedCommandDemonstration(
        json_plan='{"plans": []}',
        instruction="",
        executor_type=RealRobotPlanExecutor,
        analysis_engine=analysis_engine,
    )


def test_real_robot_run_starts_the_analysis_engine_on_the_real_camera(
    real_robot_demonstration: RobotDemonstration,
    analysis_engine: RecordingAnalysisEngine,
    demonstration_world: World,
) -> None:
    """
    Without a simulation, the analysis engine is started on its own, to look through the
    real head camera.
    """
    real_robot_demonstration.start_simulation(demonstration_world)

    assert analysis_engine.starts == 1
    assert real_robot_demonstration.started_perception is analysis_engine


def test_real_robot_context_lets_the_plan_detect_people_without_capturing_frames(
    real_robot_demonstration: RobotDemonstration,
    analysis_engine: RecordingAnalysisEngine,
    demonstration_world: World,
) -> None:
    """
    On the real robot the plan's context gives access to the robot and to detecting
    people, and captures no simulated camera frame.
    """
    real_robot_demonstration.start_simulation(demonstration_world)

    [robot_access, _, person_detection] = (
        real_robot_demonstration.build_context_extensions(demonstration_world)
    )

    assert isinstance(robot_access, RobotAccess)
    assert isinstance(person_detection, PersonDetection)
    assert person_detection.query is real_robot_demonstration.query


def test_object_detection_lets_robokudo_answer_the_searches_instead_of_people(
    gpsr_demo: ModuleType, demonstration_world: World
) -> None:
    """
    With RoboKudo's object detection running, the plan's context lets RoboKudo answer
    what the searches detect, and asks it about no person.
    """
    demonstration = gpsr_demo.GeneratedCommandDemonstration(
        json_plan='{"plans": []}',
        instruction="",
        executor_type=RealRobotPlanExecutor,
        analysis_engine=RecordingAnalysisEngine(
            analysis_engine=AnalysisEngineModule.OBJECT_DETECTION
        ),
    )

    [robot_access, _, plan_rewriting] = demonstration.build_context_extensions(
        demonstration_world
    )

    assert isinstance(robot_access, RobotAccess)
    assert isinstance(plan_rewriting, PlanRewriting)
    [transformation] = plan_rewriting.transformations
    assert isinstance(transformation, DetectWithRoboKudo)


def test_tearing_down_a_real_robot_run_stops_the_analysis_engine(
    real_robot_demonstration: RobotDemonstration,
    analysis_engine: RecordingAnalysisEngine,
    demonstration_world: World,
) -> None:
    """
    Tearing down stops the analysis engine the run started, once.
    """
    real_robot_demonstration.start_simulation(demonstration_world)

    real_robot_demonstration.tear_down()

    assert analysis_engine.stops == 1
    assert real_robot_demonstration.started_perception is None


def test_tearing_down_before_perception_started_stops_nothing(
    real_robot_demonstration: RobotDemonstration,
    analysis_engine: RecordingAnalysisEngine,
) -> None:
    """
    A run that failed before its perception started has no analysis engine to stop.
    """
    real_robot_demonstration.tear_down()

    assert analysis_engine.stops == 0


# %% Perceiving in simulation


@pytest.fixture
def simulated_demonstration(
    gpsr_demo: ModuleType, analysis_engine: RecordingAnalysisEngine
) -> RobotDemonstration:
    """
    The demonstration of a command without plans in MuJoCo, with perception.
    """
    return gpsr_demo.GeneratedCommandDemonstration(
        json_plan='{"plans": []}',
        instruction="",
        analysis_engine=analysis_engine,
    )


def test_simulated_run_perceives_through_the_simulated_head_camera(
    simulated_demonstration: RobotDemonstration,
    analysis_engine: RecordingAnalysisEngine,
) -> None:
    """
    In a physically simulated run, the analysis engine runs inside the simulated
    perception of the demonstration, which starts and stops it.
    """
    assert isinstance(
        simulated_demonstration.simulated_perception, RoboKudoSimulatedPerception
    )
    assert (
        simulated_demonstration.simulated_perception.analysis_engine is analysis_engine
    )


def test_capturing_frames_survives_rebinding_to_a_world_copy(
    simulated_demonstration: RobotDemonstration, demonstration_world: World
) -> None:
    """
    A statement trial rebinds the context extensions to a copy of the world; the frame
    capture of the copy captures through the same simulated perception.
    """
    perception = simulated_demonstration.simulated_perception
    capture = CameraFrameCapture(capture_frame=perception.capture_frame)

    rebound = demonstration_world.rebind_world_entities(capture)

    assert rebound.capture_frame.__self__ is perception
