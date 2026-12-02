"""
Tests for mapping a command generator's plans to the actions the robot performs.
"""

from __future__ import annotations

# %% Imports
import json
from pathlib import Path
from unittest.mock import Mock

import numpy
import pytest
from typing_extensions import Any

from krrood.patterns.path_enumeration import PathEnumeration

from coraplex.exceptions import (
    LocationNotInWorld,
    LocationWithoutBody,
    MissingActionArgument,
    NoFreeTableInRoom,
    NoPersonFound,
    NoRoomToSearch,
    NothingToFind,
    ObjectNotGraspable,
    ObjectNotInRoom,
    UnmappedActionType,
)
from coraplex.robot_plans.generated_commands import (
    ActionMapper,
    ActionType,
    DetectedObjectType,
    FindPersonAction,
    FreeSpaceFinder,
    GeneratedCommand,
    GeneratedPlan,
    InstructionGiver,
    MoveAndPickUpTouchingAction,
    NavigateToPlaceAction,
    PayloadKey,
    PersonDetection,
    PersonReference,
    PlannedAction,
    SpokenText,
    WorldReferenceResolver,
)
from coraplex.perception import RoboKudoQuery, RoboKudoQueryTask
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.composite.searching import SearchRoomAction
from coraplex.robot_plans.actions.composite.transporting import (
    MoveAndPlaceAction,
)
from coraplex.robot_plans.actions.composite.facing import FaceAndLookAtAction
from coraplex.robot_plans.actions.core.navigation import (
    FaceAtAction,
    GetReadyToDriveAction,
    LookAtAction,
    NavigateAction,
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from coraplex.robot_plans.actions.core.placing import YawKeepingPlaceAction
from coraplex.robot_plans.actions.core.talking import TalkingAction
from cramph.context import ContextExtension, StatechartContext
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Point3,
    Pose,
    Pose2D,
)
from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.transformation_by_room import RoomVisitPlanner
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.reasoning.predicates import OverFloorPlan
from semantic_digital_twin.reasoning.queries import (
    find_objects_in_room,
    find_the_room_of_an_object,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bedroom,
    Floor,
    Human,
    Kitchen,
    LivingRoom,
    Milk,
    Room,
    Table,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
)
from semantic_digital_twin.world_description.world_entity import (
    Body,
    SemanticAnnotation,
)


# %% Test resources


class CommandGeneratorAnswer(PathEnumeration):
    """
    Answers of the command generator, kept as the JSON files it writes.
    """

    TWO_TASKS = Path(__file__).parents[2] / "dataset" / "generated_command.json"
    """
    Driving to the kitchen and to the living room table, and finding the apple.
    """


# %% Fixtures


@pytest.fixture
def payload() -> dict[str, Any]:
    """
    A command with two tasks, as the command generator answers it.
    """
    return json.loads(CommandGeneratorAnswer.TWO_TASKS.read_text())


@pytest.fixture
def pr2_context(
    apartment_world_pr2_copy_with_context: tuple[
        World, AbstractRobot, list[ContextExtension]
    ],
) -> StatechartContext:
    """
    The context of a plan of the PR2 in the apartment, with the milk on the table.
    """
    world, robot, extensions = apartment_world_pr2_copy_with_context
    return StatechartContext.with_extensions(world=world, extensions=extensions)


@pytest.fixture
def context(kitchen_environment_with_rooms: World) -> StatechartContext:
    """
    A context whose world has a kitchen and a living room for the steps to name.
    """
    return StatechartContext(world=kitchen_environment_with_rooms)


@pytest.fixture
def context_with_robot(
    kitchen_environment_with_rooms: World, hsr_world_copy: World
) -> StatechartContext:
    """
    A context whose world has a kitchen and a living room for the steps to name, and
    the HSR that performs the plan.
    """
    world = kitchen_environment_with_rooms
    world.merge_world(hsr_world_copy)
    [robot] = world.get_semantic_annotations_by_type(HSRB)
    return StatechartContext.with_extensions(
        world=world, extensions=[RobotAccess(robot=robot)]
    )


@pytest.fixture
def kitchen() -> Kitchen:
    """
    A kitchen outside of any world, as the location a step names.
    """
    return Kitchen(
        floor=Floor(root=Body(name=PrefixedName("kitchen_floor"))),
        name=PrefixedName("kitchen"),
    )


@pytest.fixture
def living_room() -> LivingRoom:
    """
    A living room outside of any world, as the location a step names.
    """
    return LivingRoom(
        floor=Floor(root=Body(name=PrefixedName("living_room_floor"))),
        name=PrefixedName("living_room"),
    )


@pytest.fixture
def fallback_room_types() -> set[type[Room]]:
    """
    The kinds of room a step that names no room may be performed in.
    """
    return {Kitchen, LivingRoom}


# %% Test helpers


def saying(text: str, location: Room | None = None) -> PlannedAction:
    """
    :param text: What the robot says.
    :param location: The room the step names, if any.
    :return: A step that says ``text``, performed in ``location``.
    """
    return PlannedAction(
        action=TalkingAction(speaking_text=text), text=text, location=location
    )


# %% Parsing a generated command


def test_actions_keep_their_order_and_fields(
    payload: dict[str, Any], context: StatechartContext
) -> None:
    """
    The actions of a plan keep the order, the kinds and the locations they were given in.
    """
    command = GeneratedCommand.from_json(
        data=payload, instruction="go there", context=context
    )
    plan = command.plans[0]
    say = payload[PayloadKey.PLANS][0][0]
    [kitchen_annotation] = context.world.get_semantic_annotations_by_type(Kitchen)
    [living_room_annotation] = context.world.get_semantic_annotations_by_type(
        LivingRoom
    )
    talking, *drives = [action.action for action in plan.actions]
    assert type(talking) is TalkingAction
    assert [type(drive) for drive in drives] == [
        NavigateToPlaceAction,
        NavigateToPlaceAction,
    ]
    assert plan.actions[0].action.speaking_text == say[PayloadKey.TEXT]
    assert [action.location for action in plan.actions] == [
        None,
        kitchen_annotation,
        living_room_annotation,
    ]


def test_navigation_keeps_the_obstacle_clearance_from_furniture(
    payload: dict[str, Any], context: StatechartContext
) -> None:
    """
    Each navigation of a plan keeps the plan's obstacle clearance from the furniture,
    so the robot does not graze it on the way.
    """
    command = GeneratedCommand.from_json(
        data=payload, instruction="go there", context=context
    )
    drives = command.plans[0].actions[1:]
    for drive in drives:
        assert drive.action.obstacle_clearance == ActionMapper.obstacle_clearance


def test_command_keeps_the_spoken_instruction(
    payload: dict[str, Any], context: StatechartContext
) -> None:
    """
    The command remembers the instruction its plans were written for.
    """
    command = GeneratedCommand.from_json(
        data=payload, instruction="go there", context=context
    )
    assert command.instruction == "go there"


def test_navigation_drives_to_free_floor_in_each_room_it_names(
    payload: dict[str, Any], context_with_robot: StatechartContext
) -> None:
    """
    Each navigation to a room drives, torso lowered, to a spot on the room's floor where
    the base keeps the plan's obstacle clearance, as the path to it does.
    """
    command = GeneratedCommand.from_json(
        data=payload, instruction="go there", context=context_with_robot
    )
    world = context_with_robot.world
    robot = context_with_robot.require_extension(extension_type=RobotAccess).robot
    for planned_action in command.plans[0].actions[1:]:
        navigation = planned_action.action
        Statechart(context=context_with_robot).add_node(node=navigation)
        getting_ready, drive = navigation.create_steps()
        free_space = planned_action.location.floor.navigable_space(
            robot=robot, margin=navigation.obstacle_clearance
        )
        goal = drive._kwargs_["planar_goal_pose"]
        assert isinstance(getting_ready, GetReadyToDriveAction)
        assert drive._type_ is PathPlanningNavigateAction
        assert free_space.is_free(
            point=world.transform(
                goal.position, free_space.search_space.reference_frame
            )
        )


def test_navigation_to_furniture_stands_on_free_floor_facing_it(
    context_with_robot: StatechartContext,
) -> None:
    """
    A navigation to furniture drives to free floor next to it, facing it.
    """
    navigation = PlannedAction.from_json(
        data={PayloadKey.ACTION: ActionType.NAVIGATE, PayloadKey.LOCATION: "table"},
        context=context_with_robot,
    )
    world = context_with_robot.world
    robot = context_with_robot.require_extension(extension_type=RobotAccess).robot
    Statechart(context=context_with_robot).add_node(node=navigation.action)
    _, drive = navigation.action.create_steps()
    goal = drive._kwargs_["planar_goal_pose"]
    table_position = navigation.location.root.global_pose.position
    free_space = find_the_room_of_an_object(navigation.location).floor.navigable_space(
        robot=robot, margin=navigation.action.obstacle_clearance
    )
    assert free_space.is_free(
        point=world.transform(goal.position, free_space.search_space.reference_frame)
    )
    assert float(goal.yaw) == pytest.approx(
        numpy.arctan2(
            float(table_position.y) - float(goal.y),
            float(table_position.x) - float(goal.x),
        )
    )


# %% Rejecting steps that cannot be mapped


def test_action_kind_not_mapped_yet_raises(context: StatechartContext) -> None:
    """
    A kind of step the robot cannot perform yet is rejected instead of becoming no
    action.
    """
    with pytest.raises(UnmappedActionType):
        PlannedAction.from_json(
            data={PayloadKey.ACTION: ActionType.OPEN}, context=context
        )


def test_unknown_action_kind_raises(context: StatechartContext) -> None:
    """
    A kind of step the command generator made up is rejected.
    """
    with pytest.raises(UnmappedActionType):
        PlannedAction.from_json(data={PayloadKey.ACTION: "dance"}, context=context)


@pytest.mark.parametrize(
    "action, missing_argument",
    [
        (ActionType.SAY, PayloadKey.TEXT),
        (ActionType.NAVIGATE, PayloadKey.LOCATION),
        (ActionType.PICK_UP, PayloadKey.OBJECT),
        (ActionType.PLACE, PayloadKey.OBJECT),
    ],
)
def test_step_without_its_argument_names_the_missing_argument(
    context: StatechartContext, action: ActionType, missing_argument: PayloadKey
) -> None:
    """
    A step that lacks the argument its kind needs names that argument.
    """
    with pytest.raises(MissingActionArgument) as raised:
        PlannedAction.from_json(data={PayloadKey.ACTION: action}, context=context)
    assert raised.value.argument == missing_argument


def test_placing_without_a_location_names_the_missing_location(
    context: StatechartContext,
) -> None:
    """
    A placing step that names the object but no location names the location as missing.
    """
    with pytest.raises(MissingActionArgument) as raised:
        PlannedAction.from_json(
            data={PayloadKey.ACTION: ActionType.PLACE, PayloadKey.OBJECT: "apple"},
            context=context,
        )
    assert raised.value.argument == PayloadKey.LOCATION


def test_finding_without_object_or_person_raises(context: StatechartContext) -> None:
    """
    A finding step that names neither an object nor a person is rejected.
    """
    with pytest.raises(NothingToFind):
        PlannedAction.from_json(
            data={PayloadKey.ACTION: ActionType.FIND}, context=context
        )


def test_picking_up_something_without_grasps_raises(
    context: StatechartContext,
) -> None:
    """
    An object the robot has no grasps for, such as a sofa, is rejected for picking up.
    """
    with pytest.raises(ObjectNotGraspable):
        PlannedAction.from_json(
            data={PayloadKey.ACTION: ActionType.PICK_UP, PayloadKey.OBJECT: "sofa"},
            context=context,
        )


def test_location_missing_from_the_world_raises(context: StatechartContext) -> None:
    """
    A step naming a kind of place the world has none of, such as a bedroom, is rejected.
    """
    with pytest.raises(LocationNotInWorld) as raised:
        PlannedAction.from_json(
            data={
                PayloadKey.ACTION: ActionType.NAVIGATE,
                PayloadKey.LOCATION: "bedroom",
            },
            context=context,
        )
    assert raised.value.location_type is Bedroom


def test_standing_next_to_a_location_without_a_body_raises(
    kitchen_environment_with_rooms: World,
) -> None:
    """
    The robot cannot stand next to a location that has no body.
    """
    location = SemanticAnnotation(name=PrefixedName("somewhere"))
    mapper = ActionMapper(
        context=StatechartContext(world=kitchen_environment_with_rooms)
    )
    with pytest.raises(LocationWithoutBody):
        mapper.create_navigation(location=location)


# %% Finding the person a step names


def test_person_is_found_whatever_the_description_says(
    context: StatechartContext,
) -> None:
    """
    A person described in free text is the person in the world, not an annotation of
    that name.
    """
    with context.world.modify_world():
        person = Human.create_with_new_body_in_world(
            name="visitor",
            world=context.world,
            world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(x=1, y=1),
        )
    action = PlannedAction.from_json(
        data={
            PayloadKey.ACTION: ActionType.FIND,
            PayloadKey.PERSON: "person pointing to the right",
        },
        context=context,
    )
    assert isinstance(action.action, FindPersonAction)
    assert action.action.person is person


def test_finding_a_person_in_a_world_without_people_raises(
    context: StatechartContext,
) -> None:
    """
    A person cannot be found in a world without any.
    """
    with pytest.raises(NoPersonFound):
        PlannedAction.from_json(
            data={PayloadKey.ACTION: ActionType.FIND, PayloadKey.PERSON: "person"},
            context=context,
        )


# %% Finding the person in the room a plan goes to


@pytest.fixture
def people_in_both_rooms(context: StatechartContext) -> dict[type[Room], Human]:
    """
    A person in the kitchen and, added after them, one in the living room.
    """
    positions = {Kitchen: (1, 1), LivingRoom: (9.2, 9.2)}
    with context.world.modify_world():
        return {
            room_type: Human.create_with_new_body_in_world(
                name=f"{room_type.__name__}_visitor",
                world=context.world,
                world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(
                    x=x, y=y
                ),
            )
            for room_type, (x, y) in positions.items()
        }


@pytest.fixture
def living_room_step() -> dict[str, str]:
    """
    A step that drives to the living room.
    """
    return {
        PayloadKey.ACTION: ActionType.NAVIGATE,
        PayloadKey.LOCATION: "living room",
    }


@pytest.fixture
def find_person_step() -> dict[str, str]:
    """
    A step that finds a person without naming a room.
    """
    return {PayloadKey.ACTION: ActionType.FIND, PayloadKey.PERSON: "person"}


def test_person_is_found_in_the_room_the_plan_drove_to(
    context: StatechartContext,
    people_in_both_rooms: dict[type[Room], Human],
    living_room_step: dict[str, str],
    find_person_step: dict[str, str],
) -> None:
    """
    Finding a person without naming a room finds the one in the room the plan drove to,
    also when the robot speaks in between.
    """
    talking = {PayloadKey.ACTION: ActionType.SAY, PayloadKey.TEXT: "Hello"}
    command = GeneratedCommand.from_json(
        data={PayloadKey.PLANS: [[living_room_step, talking, find_person_step]]},
        instruction="ask the person in the living room",
        context=context,
    )
    assert command.plans[0].actions[-1].person is people_in_both_rooms[LivingRoom]


def test_person_is_found_in_the_room_the_finding_names(
    context: StatechartContext,
    people_in_both_rooms: dict[type[Room], Human],
    living_room_step: dict[str, str],
    find_person_step: dict[str, str],
) -> None:
    """
    The room a finding names takes precedence over the one the plan drove to.
    """
    find_in_kitchen = {**find_person_step, PayloadKey.LOCATION: "kitchen"}
    command = GeneratedCommand.from_json(
        data={PayloadKey.PLANS: [[living_room_step, find_in_kitchen]]},
        instruction="find the person in the kitchen",
        context=context,
    )
    assert command.plans[0].actions[-1].person is people_in_both_rooms[Kitchen]


def test_room_a_plan_drove_to_is_forgotten_once_it_goes_elsewhere(
    context: StatechartContext,
    people_in_both_rooms: dict[type[Room], Human],
    living_room_step: dict[str, str],
    find_person_step: dict[str, str],
) -> None:
    """
    After the plan went on to a table, the person is searched for in every room.
    """
    to_table = {PayloadKey.ACTION: ActionType.NAVIGATE, PayloadKey.LOCATION: "table"}
    command = GeneratedCommand.from_json(
        data={PayloadKey.PLANS: [[living_room_step, to_table, find_person_step]]},
        instruction="find the person",
        context=context,
    )
    assert command.plans[0].actions[-1].person is people_in_both_rooms[Kitchen]


def test_room_a_plan_drove_to_does_not_affect_the_next_plan(
    context: StatechartContext,
    people_in_both_rooms: dict[type[Room], Human],
    living_room_step: dict[str, str],
    find_person_step: dict[str, str],
) -> None:
    """
    Each plan of a command searches for people independently of the others.
    """
    command = GeneratedCommand.from_json(
        data={PayloadKey.PLANS: [[living_room_step], [find_person_step]]},
        instruction="go to the living room and find the person",
        context=context,
    )
    assert command.plans[1].actions[0].person is people_in_both_rooms[Kitchen]


def test_no_person_in_the_room_the_plan_drove_to_raises(
    context: StatechartContext,
    living_room_step: dict[str, str],
    find_person_step: dict[str, str],
) -> None:
    """
    A person in another room does not replace one missing in the room the plan drove to.
    """
    with context.world.modify_world():
        Human.create_with_new_body_in_world(
            name="visitor",
            world=context.world,
            world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(x=1, y=1),
        )
    with pytest.raises(NoPersonFound):
        GeneratedCommand.from_json(
            data={PayloadKey.PLANS: [[living_room_step, find_person_step]]},
            instruction="ask the person in the living room",
            context=context,
        )


# %% Finding the object a step names


def test_object_to_place_is_found_outside_the_target_room(
    kitchen_environment_with_rooms: World,
) -> None:
    """
    An object to place is found by its name, wherever it stands.
    """
    [living_room_annotation] = (
        kitchen_environment_with_rooms.get_semantic_annotations_by_type(LivingRoom)
    )
    apple = kitchen_environment_with_rooms.get_semantic_annotation_by_name("apple")
    found = WorldReferenceResolver(world=kitchen_environment_with_rooms).resolve_object(
        object_name="apple",
        action_type=ActionType.PLACE,
        location=living_room_annotation,
    )
    assert found is apple


def test_object_to_pick_up_is_found_in_the_named_room(
    kitchen_environment_with_rooms: World,
) -> None:
    """
    An object to pick up is found in the room the step names.
    """
    [kitchen_annotation] = (
        kitchen_environment_with_rooms.get_semantic_annotations_by_type(Kitchen)
    )
    apple = kitchen_environment_with_rooms.get_semantic_annotation_by_name("apple")
    found = WorldReferenceResolver(world=kitchen_environment_with_rooms).resolve_object(
        object_name="apple", action_type=ActionType.PICK_UP, location=kitchen_annotation
    )
    assert found is apple


def test_object_to_pick_up_missing_from_the_named_room_raises(
    kitchen_environment_with_rooms: World,
) -> None:
    """
    An object to pick up that the named room does not hold is not found.
    """
    [living_room_annotation] = (
        kitchen_environment_with_rooms.get_semantic_annotations_by_type(LivingRoom)
    )
    with pytest.raises(ObjectNotInRoom):
        WorldReferenceResolver(world=kitchen_environment_with_rooms).resolve_object(
            object_name="apple",
            action_type=ActionType.PICK_UP,
            location=living_room_annotation,
        )


def test_object_to_pick_up_is_the_one_in_the_named_room_not_the_one_of_its_name(
    kitchen_environment_with_rooms: World,
) -> None:
    """
    Of two bananas, the one in the named room is picked up, not the one whose name the
    step gives.
    """
    [kitchen_annotation] = (
        kitchen_environment_with_rooms.get_semantic_annotations_by_type(Kitchen)
    )
    banana_in_kitchen = kitchen_environment_with_rooms.get_semantic_annotation_by_name(
        "banana1"
    )
    found = WorldReferenceResolver(world=kitchen_environment_with_rooms).resolve_object(
        object_name="banana",
        action_type=ActionType.PICK_UP,
        location=kitchen_annotation,
    )
    assert found is banana_in_kitchen


# %% Searching a room for the object a step names


def test_search_result_is_spoken_after_the_search(
    context: StatechartContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The reported surface is read from the search when the report runs.
    """
    plan = GeneratedPlan.from_json(
        data=[
            {PayloadKey.ACTION: ActionType.FIND, PayloadKey.OBJECT: "apple"},
            {PayloadKey.ACTION: ActionType.SAY, PayloadKey.TEXT: SpokenText.RESULT},
        ],
        context=context,
    )
    search, report = plan.actions
    surface = context.world.get_semantic_annotation_by_name("sofa")
    assert report.action.search is search.action
    [publisher] = report.action.create_steps()
    publisher._publisher = Mock()
    monkeypatch.setattr(
        SearchRoomAction, "found_surface", property(lambda self: surface)
    )
    publisher.on_start()
    assert publisher._publisher.publish.call_args.args[0].data == (
        f"I found the apple on {surface.name}."
    )


def test_picking_up_searches_for_the_object_first(
    context_with_robot: StatechartContext,
) -> None:
    """
    Picking an object up searches its room before approaching it.
    """
    plan = GeneratedPlan.from_json(
        data=[{PayloadKey.ACTION: ActionType.PICK_UP, PayloadKey.OBJECT: "apple"}],
        context=context_with_robot,
    )
    search, pickup = plan.actions
    apple = context_with_robot.world.get_semantic_annotation_by_name("apple")
    assert isinstance(search.action, SearchRoomAction)
    assert search.action.object_type is type(apple)
    assert search.action.room is find_the_room_of_an_object(apple)
    assert pickup.object_annotation is apple


def test_finding_an_object_searches_the_named_room_for_its_kind(
    context: StatechartContext,
) -> None:
    """
    Finding an object in a named room searches that room for objects of its kind.
    """
    [kitchen_annotation] = context.world.get_semantic_annotations_by_type(Kitchen)
    apple = context.world.get_semantic_annotation_by_name("apple")
    finding = PlannedAction.from_json(
        data={
            PayloadKey.ACTION: ActionType.FIND,
            PayloadKey.OBJECT: "apple",
            PayloadKey.LOCATION: "kitchen",
        },
        context=context,
    )
    assert isinstance(finding.action, SearchRoomAction)
    assert finding.action.object_type is type(apple)
    assert finding.action.room is kitchen_annotation


def test_finding_an_object_searches_the_room_the_plan_went_to(
    context: StatechartContext,
) -> None:
    """
    Finding an object without naming a room searches the room the plan last went to,
    wherever the world holds the object.
    """
    [living_room_annotation] = context.world.get_semantic_annotations_by_type(
        LivingRoom
    )
    plan = GeneratedPlan.from_json(
        data=[
            {
                PayloadKey.ACTION: ActionType.NAVIGATE,
                PayloadKey.LOCATION: "living room",
            },
            {PayloadKey.ACTION: ActionType.FIND, PayloadKey.OBJECT: "apple"},
        ],
        context=context,
    )
    assert plan.actions[1].action.room is living_room_annotation


def test_finding_an_object_without_a_room_searches_the_room_it_stands_in(
    payload: dict[str, Any], context: StatechartContext
) -> None:
    """
    Finding an object without a room to go by searches the room the world holds it in.
    """
    [kitchen_annotation] = context.world.get_semantic_annotations_by_type(Kitchen)
    command = GeneratedCommand.from_json(
        data=payload, instruction="find the apple", context=context
    )
    finding = command.plans[1].actions[1]
    assert finding.action.room is kitchen_annotation


def test_finding_an_object_outside_every_room_without_a_room_raises(
    context: StatechartContext,
) -> None:
    """
    An object that stands in no room cannot be searched for without naming a room.
    """
    with context.world.modify_world():
        Milk.create_with_new_body_in_world(
            name="lost_milk",
            world=context.world,
            world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(
                x=-10.0, y=-10.0
            ),
        )
    with pytest.raises(NoRoomToSearch):
        PlannedAction.from_json(
            data={PayloadKey.ACTION: ActionType.FIND, PayloadKey.OBJECT: "milk"},
            context=context,
        )


def test_mapped_object_search_keeps_the_obstacle_clearance_of_the_mapper(
    context: StatechartContext,
) -> None:
    """
    Searching a room for an object keeps the obstacle clearance the plan's mapper keeps.
    """
    [kitchen_annotation] = context.world.get_semantic_annotations_by_type(Kitchen)
    apple = context.world.get_semantic_annotation_by_name("apple")
    mapper = ActionMapper(context=context, obstacle_clearance=0.4)
    search = mapper.create_finding(
        object_type=type(apple), person=None, room=kitchen_annotation
    )
    assert search.obstacle_clearance == mapper.obstacle_clearance


def test_finding_an_object_its_world_names_otherwise_searches_for_its_kind(
    context: StatechartContext,
) -> None:
    """
    Finding an object searches for its kind, also where the world names no object as
    the step does, as on the real robot.
    """
    [kitchen_annotation] = context.world.get_semantic_annotations_by_type(Kitchen)
    banana = context.world.get_semantic_annotation_by_name("banana1")
    plan = GeneratedPlan.from_json(
        data=[
            {PayloadKey.ACTION: ActionType.NAVIGATE, PayloadKey.LOCATION: "kitchen"},
            {PayloadKey.ACTION: ActionType.FIND, PayloadKey.OBJECT: "banana"},
        ],
        context=context,
    )
    search = plan.actions[-1].action
    assert isinstance(search, SearchRoomAction)
    assert search.object_type is type(banana)
    assert search.room is kitchen_annotation


# %% Finding what no class is named like


def test_finding_what_no_class_is_named_like_looks_at_the_place_the_plan_went_to(
    context: StatechartContext,
) -> None:
    """
    A step that finds something no class is named like, such as ``what``, looks at the
    furniture the plan went to instead.
    """
    plan = GeneratedPlan.from_json(
        data=[
            {PayloadKey.ACTION: ActionType.NAVIGATE, PayloadKey.LOCATION: "table"},
            {PayloadKey.ACTION: ActionType.FIND, PayloadKey.OBJECT: "what"},
        ],
        context=context,
    )
    drive, looking = plan.actions
    assert isinstance(looking.action, FaceAtAction)
    assert looking.action.look_target.reference_frame is drive.location.root
    assert looking.location is drive.location


def test_finding_what_no_class_is_named_like_without_furniture_to_look_at_is_left_out(
    context: StatechartContext,
) -> None:
    """
    Without furniture the plan went to, such a step leaves no action and the plan goes
    on.
    """
    plan = GeneratedPlan.from_json(
        data=[
            {PayloadKey.ACTION: ActionType.NAVIGATE, PayloadKey.LOCATION: "kitchen"},
            {PayloadKey.ACTION: ActionType.FIND, PayloadKey.OBJECT: "what"},
            {PayloadKey.ACTION: ActionType.SAY, PayloadKey.TEXT: "done"},
        ],
        context=context,
    )
    assert [action.text for action in plan.actions] == [None, "done"]


# %% Steps that name the instruction giver


@pytest.fixture
def giver_context(context: StatechartContext) -> StatechartContext:
    """
    The context of :func:`context` with the person in the kitchen who gave the
    instruction.
    """
    with context.world.modify_world():
        giver = Human.create_with_new_body_in_world(
            name="giver",
            world=context.world,
            world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(x=1, y=1),
        )
    return StatechartContext.with_extensions(
        world=context.world, extensions=[InstructionGiver(person=giver)]
    )


def test_steps_naming_me_return_to_the_instruction_giver_once(
    giver_context: StatechartContext,
) -> None:
    """
    Consecutive steps that go to, look for or give to ``me`` become one return to the
    instruction giver; handing over is left out.
    """
    me = PersonReference.INSTRUCTION_GIVER
    plan = GeneratedPlan.from_json(
        data=[
            {PayloadKey.ACTION: ActionType.NAVIGATE, PayloadKey.LOCATION: "kitchen"},
            {PayloadKey.ACTION: ActionType.NAVIGATE, PayloadKey.LOCATION: me},
            {PayloadKey.ACTION: ActionType.FIND, PayloadKey.PERSON: me},
            {
                PayloadKey.ACTION: ActionType.GIVE,
                PayloadKey.OBJECT: "apple",
                PayloadKey.PERSON: me,
            },
        ],
        context=giver_context,
    )
    giver = giver_context.require_extension(extension_type=InstructionGiver).person
    drive, returning = plan.actions
    assert isinstance(returning.action, FindPersonAction)
    assert returning.person is giver
    assert returning.location is find_the_room_of_an_object(giver)


def test_returning_to_the_instruction_giver_does_not_ask_the_perception(
    giver_context: StatechartContext,
) -> None:
    """
    The robot returns to the instruction giver without asking the perception to detect
    them, even where it detects the people it looks for.
    """
    context = StatechartContext.with_extensions(
        world=giver_context.world,
        extensions=[
            giver_context.require_extension(extension_type=InstructionGiver),
            PersonDetection(query=RoboKudoQuery(object_type=DetectedObjectType.HUMAN)),
        ],
    )
    plan = GeneratedPlan.from_json(
        data=[
            {
                PayloadKey.ACTION: ActionType.NAVIGATE,
                PayloadKey.LOCATION: PersonReference.INSTRUCTION_GIVER,
            }
        ],
        context=context,
    )
    [returning] = plan.actions
    assert returning.action.detection is None


def test_saying_something_to_me_first_returns_to_the_instruction_giver(
    giver_context: StatechartContext,
) -> None:
    """
    A step that says something to ``me`` returns to the instruction giver, then says it.
    """
    plan = GeneratedPlan.from_json(
        data=[
            {
                PayloadKey.ACTION: ActionType.SAY,
                PayloadKey.TEXT: "hello",
                PayloadKey.PERSON: PersonReference.INSTRUCTION_GIVER,
            }
        ],
        context=giver_context,
    )
    giver = giver_context.require_extension(extension_type=InstructionGiver).person
    returning, saying = plan.actions
    assert returning.person is giver
    assert saying.action.speaking_text == "hello"


def test_instruction_saying_me_returns_to_the_giver_before_reporting(
    giver_context: StatechartContext,
) -> None:
    """
    If only the instruction says ``me``, the robot returns to the instruction giver at
    the end, before it reports what it found out.
    """
    command = GeneratedCommand.from_json(
        data={
            PayloadKey.PLANS: [
                [
                    {
                        PayloadKey.ACTION: ActionType.NAVIGATE,
                        PayloadKey.LOCATION: "kitchen",
                    },
                    {
                        PayloadKey.ACTION: ActionType.SAY,
                        PayloadKey.TEXT: SpokenText.RESULT,
                    },
                ]
            ]
        },
        instruction="tell me what is in the kitchen",
        context=giver_context,
    )
    giver = giver_context.require_extension(extension_type=InstructionGiver).person
    drive, returning, report = command.plans[0].actions
    assert returning.person is giver
    assert report.text == SpokenText.RESULT


def test_instruction_without_me_does_not_return_to_the_giver(
    giver_context: StatechartContext,
) -> None:
    """
    An instruction that does not say ``me`` leaves the robot where its plans end.
    """
    command = GeneratedCommand.from_json(
        data={
            PayloadKey.PLANS: [
                [
                    {
                        PayloadKey.ACTION: ActionType.NAVIGATE,
                        PayloadKey.LOCATION: "kitchen",
                    }
                ]
            ]
        },
        instruction="go to the kitchen",
        context=giver_context,
    )
    [drive] = command.plans[0].actions
    assert isinstance(drive.action, NavigateToPlaceAction)


# %% The room a step is performed in


def test_step_naming_a_room_is_performed_there(context: StatechartContext) -> None:
    """
    A step naming a room is performed in that kind of room.
    """
    [kitchen_annotation] = context.world.get_semantic_annotations_by_type(Kitchen)
    assert saying("go", kitchen_annotation).room_type is Kitchen


def test_step_naming_an_object_is_performed_in_its_room(
    context: StatechartContext,
) -> None:
    """
    A step naming an object is performed in the room the object stands in.
    """
    apple = context.world.get_semantic_annotation_by_name("apple")
    step = PlannedAction(
        action=TalkingAction(speaking_text="take"), object_annotation=apple
    )
    assert step.room_type is Kitchen


def test_step_naming_nothing_is_performed_wherever_the_robot_is() -> None:
    """
    A step naming neither a place nor an object has no room of its own.
    """
    assert saying("hello").room_type is None


# %% Approaching and manipulating


def test_picking_up_grasps_the_object_where_it_stands_by_then(
    pr2_context: StatechartContext,
) -> None:
    """
    Picking up approaches the object and leaves where to stand and how to grasp open
    until the robot picks it up, so it takes the object where it stands by then, such
    as where a search found it.
    """
    [milk] = pr2_context.world.get_semantic_annotations_by_type(Milk)
    pick_up = ActionMapper(context=pr2_context).create_pick_up(named_object=milk)
    Statechart(context=pr2_context).add_node(node=pick_up)
    _, _, manipulation, *_ = pick_up.create_steps()
    assert pick_up.manipulated_location.reference_frame is milk.root
    assert manipulation._type_ is MoveAndPickUpTouchingAction


def test_mapped_pick_up_keeps_the_obstacle_clearance_of_the_mapper(
    pr2_context: StatechartContext,
) -> None:
    """
    Picking up in a plan approaches the object keeping the obstacle clearance the
    plan's mapper keeps.
    """
    [milk] = pr2_context.world.get_semantic_annotations_by_type(Milk)
    mapper = ActionMapper(context=pr2_context, obstacle_clearance=0.4)
    pick_up = mapper.create_pick_up(named_object=milk)
    assert pick_up.obstacle_clearance == mapper.obstacle_clearance


def test_approach_drives_around_the_furniture_before_manipulating(
    pr2_context: StatechartContext,
) -> None:
    """
    Before manipulating, the robot lowers its torso and drives around the furniture,
    keeping the approach's obstacle clearance, to where it sees its target.
    """
    [milk] = pr2_context.world.get_semantic_annotations_by_type(Milk)
    pick_up = ActionMapper(context=pr2_context, obstacle_clearance=0.2).create_pick_up(
        named_object=milk
    )
    Statechart(context=pr2_context).add_node(node=pick_up)
    getting_ready, drive, manipulation, *_ = pick_up.create_steps()
    assert isinstance(getting_ready, GetReadyToDriveAction)
    assert drive._type_ is PathPlanningNavigateAction
    assert drive._kwargs_["obstacle_clearance"] == pick_up.obstacle_clearance
    assert manipulation._type_ is MoveAndPickUpTouchingAction


def test_manipulating_backs_out_and_parks_the_arms_before_driving_on(
    pr2_context: StatechartContext,
) -> None:
    """
    After manipulating, the robot backs straight out by the approach's back-out
    distance, from wherever the manipulation left it, and parks its arms, so the next
    drive starts on the free floor without sweeping the arm into the furniture.
    """
    [milk] = pr2_context.world.get_semantic_annotations_by_type(Milk)
    pick_up = ActionMapper(context=pr2_context).create_pick_up(named_object=milk)
    Statechart(context=pr2_context).add_node(node=pick_up)
    *_, back_out, parking = pick_up.create_steps()
    assert isinstance(back_out, NavigateAction)
    assert back_out.planar_goal_pose.reference_frame is pick_up.robot.root
    assert numpy.hypot(
        float(back_out.planar_goal_pose.x), float(back_out.planar_goal_pose.y)
    ) == pytest.approx(pick_up.back_out_distance)
    assert isinstance(parking, ParkArmsAction)


def test_placing_keeps_the_yaw_of_the_held_object(
    pr2_context: StatechartContext,
) -> None:
    """
    Placing puts the object down turned as it is held, so the gripper reaches the
    target from where the robot stands.
    """
    [milk] = pr2_context.world.get_semantic_annotations_by_type(Milk)
    placing = ActionMapper(context=pr2_context).place_at(
        held_object=milk, target_location=milk.root.global_pose
    )
    Statechart(context=pr2_context).add_node(node=placing)
    _, _, manipulation, *_ = placing.create_steps()
    assert manipulation._kwargs_["place"]._type_ is YawKeepingPlaceAction


def test_placing_puts_the_held_object_down_at_the_target(
    pr2_context: StatechartContext,
) -> None:
    """
    Placing reaches for the target location and puts the held object down there.
    """
    [milk] = pr2_context.world.get_semantic_annotations_by_type(Milk)
    target_location = milk.root.global_pose
    placing = ActionMapper(context=pr2_context).place_at(
        held_object=milk, target_location=target_location
    )
    Statechart(context=pr2_context).add_node(node=placing)
    _, _, manipulation, *_ = placing.create_steps()
    assert placing.manipulated_location is target_location
    assert manipulation._type_ is MoveAndPlaceAction
    assert manipulation._kwargs_["place"]._kwargs_["goal_pose"] is target_location


# %% Keeping collision avoidance on while manipulating


def test_each_tried_pick_up_frees_only_grippers_and_the_arm_at_its_object(
    pr2_context: StatechartContext,
) -> None:
    """
    A pick-up's candidates are tried in a copy of the world that keeps none of the
    rules put in force after it was taken, so each candidate itself lets its arm touch
    the object and otherwise keeps the robot clear of itself and of the furniture.
    """
    collision_manager = pr2_context.world.collision_manager
    collision_manager.update_collision_matrix()
    checks_before = {
        frozenset(check.bodies())
        for check in collision_manager.collision_matrix.collision_checks
    }
    [milk] = pr2_context.world.get_semantic_annotations_by_type(Milk)
    pick_up = ActionMapper(context=pr2_context).create_pick_up(named_object=milk)
    Statechart(context=pr2_context).add_node(node=pick_up)
    _, _, manipulation, *_ = pick_up.create_steps()
    milk_pose = milk.root.global_pose
    candidate = manipulation._type_(
        navigate=NavigateAction(planar_goal_pose=Pose2D.from_pose(milk_pose)),
        face_and_look_at=FaceAndLookAtAction(
            face_at=FaceAtAction(look_target=milk_pose),
            look_at=LookAtAction(look_target=milk_pose),
        ),
        pick_up=PickUpAction(
            grasp_candidate=milk.grasp_candidates()[0], arm=pick_up.arm
        ),
    )
    Statechart(context=pr2_context).add_node(node=candidate)

    collision_manager.extend_temporary_rule(
        [
            rule
            for action in (candidate, *candidate.descendants)
            if isinstance(action, Action)
            for rule in action.create_temporary_collision_rules()
        ]
    )
    collision_manager.update_collision_matrix()

    checks_while_picking_up = {
        frozenset(check.bodies())
        for check in collision_manager.collision_matrix.collision_checks
    }
    [robot] = pr2_context.world.get_semantic_annotations_by_type(AbstractRobot)
    gripper_bodies = {
        body
        for end_effector in robot.all_end_effectors
        for body in end_effector.bodies_with_collision
    }
    checks_of_arm_and_object = {
        frozenset((arm_body, milk.root))
        for arm_body in pick_up.arm.bodies_with_collision
    }
    freed_checks = checks_before - checks_while_picking_up
    freed_without_gripper = {
        freed_check
        for freed_check in freed_checks
        if freed_check.isdisjoint(gripper_bodies)
    }
    assert freed_without_gripper
    assert freed_without_gripper <= checks_of_arm_and_object


# %% Finding a free place to put an object down


def test_free_pose_on_a_table_in_the_room_lies_in_the_room(
    context: StatechartContext,
) -> None:
    """
    An object put down on a table in a room is put down over that room's floor.
    """
    [kitchen_annotation] = context.world.get_semantic_annotations_by_type(Kitchen)
    apple = context.world.get_semantic_annotation_by_name("apple")
    free_pose = FreeSpaceFinder(world=context.world).pose_on_table_in_room(
        room_type=Kitchen,
        placed_object=apple,
        robot_position=Point3(reference_frame=context.world.root),
    )
    assert OverFloorPlan(pose=free_pose, floor=kitchen_annotation.floor.root)()


def test_free_pose_on_a_table_lies_on_the_side_facing_the_robot(
    context: StatechartContext,
) -> None:
    """
    An object is put down on the side of the table facing the robot, so the robot
    reaches it from the table's nearest edge.
    """
    world = context.world
    apple = world.get_semantic_annotation_by_name("apple")
    [table, *_] = find_objects_in_room(
        object_type=Table, room_type=Kitchen, world=world
    )
    table_position = table.root.global_pose.position
    free_x_coordinates = []
    for offset in (5.0, -5.0):
        robot_position = Point3(
            x=float(table_position.x) + offset,
            y=float(table_position.y),
            reference_frame=world.root,
        )
        free_pose = FreeSpaceFinder(world=world).pose_on_table_in_room(
            room_type=Kitchen, placed_object=apple, robot_position=robot_position
        )
        free_x_coordinates.append(float(world.transform(free_pose, world.root).x))
    robot_side_x, opposite_side_x = free_x_coordinates
    assert robot_side_x > opposite_side_x


def test_free_pose_on_a_table_keeps_the_object_clear_of_the_edge(
    context: StatechartContext,
) -> None:
    """
    An object put down on the side of a table facing the robot keeps its footprint the
    edge margin away from the table's edge, so it does not fall off.
    """
    world = context.world
    apple = world.get_semantic_annotation_by_name("apple")
    [table, *_] = find_objects_in_room(
        object_type=Table, room_type=Kitchen, world=world
    )
    table_position = table.root.global_pose.position
    robot_position = Point3(
        x=float(table_position.x) + 5.0,
        y=float(table_position.y),
        reference_frame=world.root,
    )
    finder = FreeSpaceFinder(world=world)

    free_pose = finder.pose_on_first_free_surface(
        surfaces=[table], placed_object=apple, robot_position=robot_position
    )

    surface_area = BoundingBoxCollection.from_shapes(table.supporting_surface.area)
    surface_area.transform_all_shapes_to_own_frame()
    surface_box = surface_area.bounding_box()
    surface_P_free = world.transform(free_pose, table.supporting_surface).position
    x, y = float(surface_P_free.x), float(surface_P_free.y)
    distance_to_edge = min(
        x - surface_box.min_x,
        surface_box.max_x - x,
        y - surface_box.min_y,
        surface_box.max_y - y,
    )
    footprint_radius = apple.root.combined_mesh.extents[:2].max() / 2
    assert distance_to_edge >= footprint_radius + finder.edge_margin


def test_free_pose_on_a_table_lies_near_the_middle_of_the_edge_facing_the_robot(
    context: StatechartContext,
) -> None:
    """
    An object is put down near the middle of the table's edge facing the robot, even
    when the robot is off to one side, so the robot can stand straight in front of it.
    """
    world = context.world
    apple = world.get_semantic_annotation_by_name("apple")
    [table, *_] = find_objects_in_room(
        object_type=Table, room_type=Kitchen, world=world
    )
    table_box = table.root.collision.as_bounding_box_collection_in_frame(
        world.root
    ).bounding_box()
    off_to_the_side = Point3(
        x=table_box.max_x + 5.0, y=table_box.max_y + 1.0, reference_frame=world.root
    )

    free_pose = FreeSpaceFinder(world=world).pose_on_first_free_surface(
        surfaces=[table], placed_object=apple, robot_position=off_to_the_side
    )

    surface_area = BoundingBoxCollection.from_shapes(table.supporting_surface.area)
    surface_area.transform_all_shapes_to_own_frame()
    surface_box = surface_area.bounding_box()
    surface_P_free = world.transform(free_pose, table.supporting_surface).position
    middle_y = (surface_box.min_y + surface_box.max_y) / 2
    assert abs(float(surface_P_free.y) - middle_y) < surface_box.width / 4


def test_room_without_a_table_has_no_free_pose(context: StatechartContext) -> None:
    """
    A room without a table offers no place to put an object down.
    """
    apple = context.world.get_semantic_annotation_by_name("apple")
    with pytest.raises(NoFreeTableInRoom):
        FreeSpaceFinder(world=context.world).pose_on_table_in_room(
            room_type=LivingRoom,
            placed_object=apple,
            robot_position=Point3(reference_frame=context.world.root),
        )


def test_no_surfaces_offer_no_free_pose(context: StatechartContext) -> None:
    """
    Without surfaces there is no place to put an object down.
    """
    apple = context.world.get_semantic_annotation_by_name("apple")
    assert (
        FreeSpaceFinder(world=context.world).pose_on_first_free_surface(
            surfaces=[],
            placed_object=apple,
            robot_position=Point3(reference_frame=context.world.root),
        )
        is None
    )


# %% Turning a plan into a command for the room transformation


def test_leading_step_without_room_joins_the_first_room(
    kitchen: Kitchen, fallback_room_types: set[type[Room]]
) -> None:
    """
    Actions before the first one naming a room are performed in that room.
    """
    plan = GeneratedPlan(
        actions=[saying("announce"), saying("go", kitchen), saying("take")]
    )
    [step] = plan.to_command(
        instruction="bring it", fallback_room_types=fallback_room_types
    ).steps
    assert step.rooms == {Kitchen}
    assert step.actions == [action.action for action in plan.actions]


def test_change_of_room_starts_a_new_step(
    kitchen: Kitchen, living_room: LivingRoom, fallback_room_types: set[type[Room]]
) -> None:
    """
    An action naming another room starts a new step.
    """
    plan = GeneratedPlan(
        actions=[
            saying("go", kitchen),
            saying("take"),
            saying("go on", living_room),
            saying("put"),
        ]
    )
    steps = plan.to_command(
        instruction="bring it", fallback_room_types=fallback_room_types
    ).steps
    assert [step.rooms for step in steps] == [{Kitchen}, {LivingRoom}]
    assert [step.actions for step in steps] == [
        [plan.actions[0].action, plan.actions[1].action],
        [plan.actions[2].action, plan.actions[3].action],
    ]


def test_plan_naming_no_room_may_run_in_any_room(
    fallback_room_types: set[type[Room]],
) -> None:
    """
    A plan that names no room may be performed in any room.
    """
    plan = GeneratedPlan(actions=[saying("hello")])
    [step] = plan.to_command(
        instruction="greet", fallback_room_types=fallback_room_types
    ).steps
    assert step.rooms == fallback_room_types


# %% Planning the room visits of several plans


def test_plans_turned_into_commands_share_a_visit_to_the_same_room(
    kitchen: Kitchen, living_room: LivingRoom, fallback_room_types: set[type[Room]]
) -> None:
    """
    Plans that name the same room are performed during one visit to it.
    """
    transport = GeneratedPlan(
        actions=[saying("take", kitchen), saying("put", living_room)]
    )
    question = GeneratedPlan(actions=[saying("ask", kitchen)])
    commands = [
        plan.to_command(instruction="tasks", fallback_room_types=fallback_room_types)
        for plan in (transport, question)
    ]
    room_visits = RoomVisitPlanner().transform_plan_by_rooms(commands)
    assert [room_visit.room for room_visit in room_visits] == [Kitchen, LivingRoom]
    assert room_visits[0].actions == [
        transport.actions[0].action,
        question.actions[0].action,
    ]


# %% Finding a person


@pytest.fixture
def visitor_context(
    pr2_context: StatechartContext,
) -> StatechartContext:
    """
    The context of the PR2 in the apartment with a person standing in it.
    """
    with pr2_context.world.modify_world():
        Human.create_with_new_body_in_world(
            name="visitor",
            world=pr2_context.world,
            world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(x=1, y=2),
        )
    return pr2_context


def test_finding_a_person_drives_in_front_of_them_and_faces_them(
    visitor_context: StatechartContext,
) -> None:
    """
    The robot drives to the viewing distance in front of the person and faces them.
    """
    person = visitor_context.world.get_semantic_annotation_by_name("visitor")
    statechart = Statechart(context=visitor_context)
    finding = FindPersonAction(person=person, obstacle_clearance=0.0)
    statechart.add_node(node=finding)
    getting_ready, drive, facing = finding.create_steps()
    expected_target = visitor_context.world.transform(
        Pose.from_xyz_rpy(
            x=finding.viewing_distance, yaw=numpy.pi, reference_frame=person.root
        ),
        visitor_context.world.root,
    )
    assert isinstance(getting_ready, GetReadyToDriveAction)
    assert drive._type_ is PathPlanningNavigateAction
    assert numpy.allclose(
        drive._kwargs_["planar_goal_pose"].to_np(),
        Pose2D.from_pose(expected_target).to_np(),
    )
    assert isinstance(facing, FaceAtAction)


def test_finding_a_person_keeps_the_obstacle_clearance_on_the_way(
    visitor_context: StatechartContext,
) -> None:
    """
    The drive to the person keeps the finding's obstacle clearance from the furniture.
    """
    person = visitor_context.world.get_semantic_annotation_by_name("visitor")
    statechart = Statechart(context=visitor_context)
    finding = FindPersonAction(person=person, obstacle_clearance=0.2)
    statechart.add_node(node=finding)
    _, drive, *_ = finding.create_steps()
    assert drive._kwargs_["obstacle_clearance"] == finding.obstacle_clearance


def test_mapped_finding_keeps_the_obstacle_clearance_of_the_mapper(
    visitor_context: StatechartContext,
) -> None:
    """
    Finding a person in a plan keeps the obstacle clearance the plan's mapper keeps.
    """
    person = visitor_context.world.get_semantic_annotation_by_name("visitor")
    mapper = ActionMapper(context=visitor_context)
    finding = mapper.create_finding(object_type=None, person=person, room=None)
    assert finding.obstacle_clearance == mapper.obstacle_clearance


def test_finding_a_person_with_a_detection_asks_the_perception(
    visitor_context: StatechartContext,
) -> None:
    """
    With a detection, the robot asks the perception pipeline once it faces the person.
    """
    person = visitor_context.world.get_semantic_annotation_by_name("visitor")
    detection = RoboKudoQuery(object_type=DetectedObjectType.HUMAN)
    statechart = Statechart(context=visitor_context)
    finding = FindPersonAction(
        person=person, detection=detection, obstacle_clearance=0.0
    )
    statechart.add_node(node=finding)
    *_, asking = finding.create_steps()
    assert isinstance(asking, RoboKudoQueryTask)
    assert asking.query is detection
