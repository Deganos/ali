"""
Mapping the plans a command generator writes for a spoken command to the actions the
robot performs.
"""

from __future__ import annotations

# %% Imports

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum

import numpy
from std_msgs.msg import String
from typing_extensions import Any, Self

from coraplex.datastructures.enums import SpeechTopic
from coraplex.exceptions import (
    LocationNotInWorld,
    LocationWithoutBody,
    MissingActionArgument,
    NoFreeStandingPose,
    NoFreeSurface,
    NoFreeTableInRoom,
    NoPersonFound,
    NoRoomToSearch,
    NothingToFind,
    ObjectNotGraspable,
    ObjectNotInRoom,
    UnmappedActionType,
)
from coraplex.locations.locations import CloseVisibilityLocation, NavigableLocation
from coraplex.perception import RoboKudoQuery, RoboKudoQueryTask
from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.base import Action, SequentialAction
from coraplex.robot_plans.actions.composite.searching import SearchRoomAction
from coraplex.robot_plans.actions.composite.transporting import (
    MoveAndPickUpAction,
    MoveAndPlaceAction,
)
from coraplex.robot_plans.actions.core.navigation import (
    FaceAtAction,
    GetReadyToDriveAction,
    NavigateAction,
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.placing import YawKeepingPlaceAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from coraplex.robot_plans.actions.core.talking import TalkingAction
from coraplex.robot_plans.task_definitions import Command, Step
from cramph.context import ContextExtension, StatechartContext
from cramph.node import StatechartNode
from giskardpy.motion_statechart.ros2_nodes.topics import PublishOnStart
from krrood.entity_query_language.factories import a, variable
from krrood.entity_query_language.query.match import Match
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Point2,
    Point3,
    Pose,
    Pose2D,
)
from semantic_digital_twin.collision_checking.collision_matrix import CollisionRule
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.reasoning.queries import (
    find_objects_in_room,
    find_the_room_of_an_object,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.semantic_annotations.class_finder import (
    SemanticAnnotationClassFinder,
)
from semantic_digital_twin.semantic_annotations.mixins import (
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Floor,
    Human,
    Room,
    Table,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
)
from semantic_digital_twin.world_description.world_entity import SemanticAnnotation


# %% Payload vocabulary


class PayloadKey(StrEnum):
    """
    The keys of a generated command's JSON payload.
    """

    PLANS = "plans"
    ACTION = "action"
    TEXT = "text"
    LOCATION = "location"
    OBJECT = "object"
    PERSON = "person"


class ActionType(StrEnum):
    """
    The kinds of action a generated plan consists of.
    """

    SAY = "say"
    NAVIGATE = "navigate"
    PICK_UP = "pick_up"
    PLACE = "place"
    FIND = "find"
    GIVE = "give"
    OPEN = "open"


class DetectedObjectType(StrEnum):
    """
    The kinds of object the robot asks its perception pipeline to detect.
    """

    HUMAN = "human"
    """
    A person, wherever they stand.
    """


class PersonReference(StrEnum):
    """
    The words an instruction and its plans refer to a person with, instead of
    describing them.
    """

    INSTRUCTION_GIVER = "me"
    """
    The person who gave the instruction.
    """

    def is_named_in_step(self, *, step: dict[str, str]) -> bool:
        """
        :param step: One step of a generated plan.
        :return: Whether the step acts on, or goes to, the person this word refers to.
        """
        return self in (step.get(PayloadKey.PERSON), step.get(PayloadKey.LOCATION))

    def is_spoken_in(self, *, instruction: str) -> bool:
        """
        :param instruction: The instruction as it was spoken.
        :return: Whether the instruction contains this word.
        """
        return re.search(rf"\b{self}\b", instruction, re.IGNORECASE) is not None


class SpokenText(StrEnum):
    """
    The texts of a generated plan that stand for something else the robot says.
    """

    RESULT = "<result>"
    """
    What the robot found out, which it reports to the instruction giver.
    """

    NO_RESULT = "I have no result to report."
    """
    What the robot says when no search result is available.
    """


# %% Context extensions


@dataclass
class PersonDetection(ContextExtension):
    """
    Lets a plan ask the perception pipeline to detect the person it found.
    """

    query: RoboKudoQuery
    """
    What the perception pipeline is asked once the robot faces a person.
    """


@dataclass(kw_only=True)
class InstructionGiver(ContextExtension):
    """
    Names the person who gave the instruction, whom ``me`` in it and in its plans refers
    to.
    """

    person: Human
    """
    The person who gave the instruction.
    """


# %% Actions


@dataclass(eq=False, repr=False, kw_only=True)
class PublishSearchResult(PublishOnStart[String]):
    """
    Publishes the surface on which a room search found its object when started.
    """

    search: SearchRoomAction
    """
    The search whose result is reported after it has run.
    """

    def on_start(self) -> None:
        """
        Differs from :meth:`~giskardpy.motion_statechart.ros2_nodes.topics.PublishOnStart.on_start`
        in publishing the search result available at the time the node starts.
        """
        surface = self.search.found_surface
        if surface is None:
            self.msg.data = SpokenText.NO_RESULT
        else:
            object_name = re.sub(
                r"(?<!^)(?=[A-Z])", " ", self.search.object_type.__name__
            ).lower()
            self.msg.data = f"I found the {object_name} on {surface.name}."
        super().on_start()


@dataclass(eq=False, repr=False, kw_only=True)
class ReportSearchResultAction(SequentialAction):
    """
    Reports the surface on which a room search found its object.
    """

    search: SearchRoomAction
    """
    The search whose result is reported after it has run.
    """

    def create_steps(self) -> list[StatechartNode]:
        return [
            PublishSearchResult(
                topic_name=SpeechTopic.TEXT_TO_SAY, msg=String(), search=self.search
            )
        ]


@dataclass(eq=False, repr=False, kw_only=True)
class NavigateToPlaceAction(SequentialAction):
    """
    Lowers the torso and looks ahead, then drives around the furniture and walls to the
    free spot nearest the middle of :attr:`place`: in it if it is a room, else next to
    it, facing it.
    """

    place: Room | HasRootBody
    """
    The place to drive to.
    """

    obstacle_clearance: float
    """
    How much further than its radius the base keeps away from the furniture, on the way
    and where it stands, in meters.
    """

    def create_steps(self) -> list[StatechartNode | Match]:
        return [
            GetReadyToDriveAction(),
            a(PathPlanningNavigateAction)(
                planar_goal_pose=self.free_standing_pose(
                    place=self.place,
                    robot=self.robot,
                    obstacle_clearance=self.obstacle_clearance,
                ),
                obstacle_clearance=self.obstacle_clearance,
            ),
        ]

    @staticmethod
    def free_standing_pose(
        *, place: Room | HasRootBody, robot: AbstractRobot, obstacle_clearance: float
    ) -> Pose2D:
        """
        :param place: The place the robot is to stand at.
        :param robot: The robot whose base stands there.
        :param obstacle_clearance: How much further than its radius the base keeps away
            from the furniture, in meters.
        :return: The spot nearest the middle of ``place`` where the base stands in the
            free space of the floor of the room ``place`` is or stands in, facing the
            middle unless ``place`` is that room.
        :raises NoFreeStandingPose: If ``place`` stands in no room.
        """
        room = place if isinstance(place, Room) else find_the_room_of_an_object(place)
        if room is None:
            raise NoFreeStandingPose(location=place)
        world = room.floor.root._world
        middle = (
            (place.floor.root if isinstance(place, Room) else place.root)
            .collision.as_bounding_box_collection_in_frame(world.root)
            .bounding_box()
            .center
        )
        free_space = room.floor.navigable_space(robot=robot, margin=obstacle_clearance)
        free_point = world.transform(
            free_space.nearest_free_point(
                point=Point2(
                    float(middle.x), float(middle.y), reference_frame=world.root
                )
            ),
            world.root,
        )
        return Pose2D.from_xy_yaw(
            x=float(free_point.x),
            y=float(free_point.y),
            yaw=(
                0.0
                if place is room
                else numpy.arctan2(
                    float(middle.y) - float(free_point.y),
                    float(middle.x) - float(free_point.x),
                )
            ),
            reference_frame=world.root,
        )


@dataclass(eq=False, repr=False, kw_only=True)
class FindPersonAction(SequentialAction):
    """
    Lowers the torso and looks ahead, drives around the furniture and walls to stand in
    front of a person, facing them, and, if a detection is given, asks the perception
    pipeline to detect them.
    """

    person: Human
    """
    The person to find.
    """

    viewing_distance: float = 2.0
    """
    How far in front of the person the robot stands, in meters.
    """

    detection: RoboKudoQuery | None = None
    """
    What the perception pipeline is asked once the robot faces the person; ``None`` to
    only drive in front of them.
    """

    obstacle_clearance: float
    """
    How much further than its radius the base keeps away from the furniture on the way
    to the person, in meters.
    """

    def create_steps(self) -> list[StatechartNode | Match]:
        viewing_pose = Pose.from_xyz_rpy(
            x=self.viewing_distance,
            yaw=numpy.pi,
            reference_frame=self.person.root,
        )
        steps: list[StatechartNode | Match] = [
            GetReadyToDriveAction(),
            a(PathPlanningNavigateAction)(
                planar_goal_pose=Pose2D.from_pose(
                    self.world.transform(viewing_pose, self.world.root)
                ),
                obstacle_clearance=self.obstacle_clearance,
            ),
            FaceAtAction(look_target=Pose(reference_frame=self.person.root)),
        ]
        if self.detection is not None:
            steps.append(RoboKudoQueryTask(query=self.detection))
        return steps


@dataclass(eq=False, repr=False, kw_only=True)
class MoveAndPickUpTouchingAction(MoveAndPickUpAction):
    """
    A :class:`MoveAndPickUpAction` whose whole arm, not only its gripper, may touch the
    object it picks up, which the wrist comes close to.
    """

    def create_temporary_collision_rules(self) -> list[CollisionRule]:
        """
        Differs from :meth:`Action.create_temporary_collision_rules` in allowing the arm
        to touch the object, also in the copy of the world a candidate is tried in.
        """
        return [
            AllowCollisionBetweenGroups(
                body_group_a=self.pick_up.arm.bodies_with_collision,
                body_group_b=[self.pick_up.grasp_candidate.graspable.root],
            )
        ]


@dataclass(eq=False, repr=False, kw_only=True)
class ApproachAndManipulateAction(SequentialAction, ABC):
    """
    Lowers the torso and looks ahead, drives around the furniture and walls to where the
    robot sees :attr:`manipulated_location` from as far off as :attr:`arm` grasps,
    performs :meth:`create_manipulation`, which drives the last stretch, then backs
    straight out by :attr:`back_out_distance` and parks the arms.
    """

    arm: Arm
    """
    The arm that manipulates.
    """

    obstacle_clearance: float
    """
    How much further than its radius the base keeps away from the furniture, on the way
    and where it stands to manipulate, in meters.
    """

    back_out_distance: float = 0.5
    """
    How far, in meters, the robot backs straight out after the manipulation, so that
    the next drive starts on the free floor and does not sweep the arm into what it
    just manipulated.
    """

    @property
    @abstractmethod
    def manipulated_location(self) -> Pose:
        """
        :return: Where the manipulation reaches to.
        """

    @abstractmethod
    def create_manipulation(self) -> Match:
        """
        :return: The manipulation, which stands where it reaches
            :attr:`manipulated_location` from, chosen once it starts.
        """

    def create_steps(self) -> list[StatechartNode | Match]:
        return [
            GetReadyToDriveAction(),
            a(PathPlanningNavigateAction)(
                planar_goal_pose=variable(
                    Pose2D,
                    domain=NavigableLocation(
                        location=CloseVisibilityLocation(
                            target_pose=self.manipulated_location,
                            context=self.context,
                            arm=self.arm,
                        ),
                        context=self.context,
                        floors=self.world.get_semantic_annotations_by_type(Floor),
                        obstacle_clearance=self.obstacle_clearance,
                    ),
                ),
                obstacle_clearance=self.obstacle_clearance,
            ),
            self.create_manipulation(),
            NavigateAction(planar_goal_pose=self.back_out_pose()),
            ParkArmsAction(arms=self.robot.all_arms),
        ]

    def back_out_pose(self) -> Pose2D:
        """
        :return: The pose :attr:`back_out_distance` straight behind the robot, relative
            to wherever the manipulation leaves it, facing the way the robot faces.
        """
        mobile_base = self.robot.mobile_base
        base_P_back_out = Point3(reference_frame=self.robot.root) + (
            -mobile_base.forward_axis * self.back_out_distance
        )
        return Pose2D.from_pose(
            HomogeneousTransformationMatrix.from_point_rotation_matrix(
                point=base_P_back_out,
                rotation_matrix=mobile_base.base_R_front,
                reference_frame=self.robot.root,
            ).pose
        )


@dataclass(eq=False, repr=False, kw_only=True)
class ApproachAndPickUpAction(ApproachAndManipulateAction):
    """
    Approaches :attr:`graspable` and picks it up where it stands by then, by the grasp
    closest to the robot.
    """

    graspable: IsGraspable
    """
    The object to pick up.
    """

    @property
    def manipulated_location(self) -> Pose:
        return Pose(reference_frame=self.graspable.root)

    def create_manipulation(self) -> Match:
        return MoveAndPickUpTouchingAction.from_graspable_by_closest_grasps(
            graspable=self.graspable,
            arm=self.arm,
            context=self.context,
            free_floor_clearance=self.obstacle_clearance,
        )


@dataclass(eq=False, repr=False, kw_only=True)
class ApproachAndPlaceAction(ApproachAndManipulateAction):
    """
    Carries :attr:`held_object` to :attr:`target_location` and puts it down there,
    turned as it is held.
    """

    held_object: IsGraspable
    """
    The object to put down, held by :attr:`arm`.
    """

    target_location: Pose
    """
    Where to put the object down.
    """

    @property
    def manipulated_location(self) -> Pose:
        return self.target_location

    def create_manipulation(self) -> Match:
        return MoveAndPlaceAction.from_goal_pose(
            goal_pose=self.target_location,
            graspable=self.held_object,
            arm=self.arm,
            context=self.context,
            place_type=YawKeepingPlaceAction,
            free_floor_clearance=self.obstacle_clearance,
        )


# %% Resolving what a step names


@dataclass(kw_only=True)
class WorldReferenceResolver:
    """
    Finds the places, objects and people the steps of a generated plan name in a world.
    """

    world: World
    """
    The world holding what the steps name.
    """

    def resolve_location(
        self, *, location_type: type[SemanticAnnotation]
    ) -> SemanticAnnotation:
        """
        :param location_type: The kind of place a step names.
        :return: The first place of that kind in :attr:`world`.
        :raises LocationNotInWorld: If :attr:`world` holds no place of that kind.
        """
        locations = self.world.get_semantic_annotations_by_type(location_type)
        if not locations:
            raise LocationNotInWorld(location_type=location_type)
        return locations[0]

    def resolve_object(
        self,
        *,
        object_name: str,
        action_type: ActionType,
        location: SemanticAnnotation | None,
    ) -> HasRootBody:
        """
        :param object_name: The name of the object as the step names it.
        :param action_type: The kind of action the step performs.
        :param location: The place the step names.
        :return: The object the step names: the first of its kind in the room the step
            names, unless the step places it there; else the one with that name.
        :raises ObjectNotInRoom: If the room holds no object of that kind.
        """
        if not isinstance(location, Room) or action_type == ActionType.PLACE:
            return self.world.get_semantic_annotation_by_name(object_name)
        object_type = SemanticAnnotationClassFinder().find(object_name)
        objects_in_room = find_objects_in_room(
            object_type=object_type, room_type=type(location), world=self.world
        )
        if not objects_in_room:
            raise ObjectNotInRoom(object_type=object_type, room=location)
        return objects_in_room[0]

    def resolve_person(
        self, *, description: str, location: SemanticAnnotation | None
    ) -> Human:
        """
        :param description: The person as the step describes them, such as ``"person
            pointing to the right"``.
        :param location: The place the step names; a room restricts the search to it.
        :return: The first person in the named room, or in :attr:`world` if the step
            names no room. The description is left for the perception to check.
        :raises NoPersonFound: If no person is there.
        """
        room = location if isinstance(location, Room) else None
        people = (
            self.world.get_semantic_annotations_by_type(Human)
            if room is None
            else find_objects_in_room(
                object_type=Human, room_type=type(room), world=self.world
            )
        )
        if not people:
            raise NoPersonFound(description=description, room=room)
        return people[0]


# %% Finding a free place to put an object down


@dataclass(kw_only=True)
class FreeSpaceFinder:
    """
    Finds free spots on the surfaces of a world to put objects down on.
    """

    world: World
    """
    The world to find the free spots in.
    """

    edge_margin: float = 0.05
    """
    The gap, in meters, an object put down on a surface keeps between its footprint and
    the surface's edge.
    """

    def placing_pose(
        self,
        *,
        location_type: type[SemanticAnnotation],
        location: Room | HasSupportingSurface,
        placed_object: HasRootBody,
        robot_position: Point3,
    ) -> Pose:
        """
        :param location_type: The kind of place the step names.
        :param location: The place the step names.
        :param placed_object: The object to put down.
        :param robot_position: Where the robot is, whose side of a surface the object is
            put down on.
        :return: Where to put the object down: on a table in a room, else on the first
            free surface of the named kind.
        :raises NoFreeTableInRoom: If no table in the named room has space.
        :raises NoFreeSurface: If no surface of the named kind has space.
        """
        if isinstance(location, Room):
            return self.pose_on_table_in_room(
                room_type=location_type,
                placed_object=placed_object,
                robot_position=robot_position,
            )
        free_pose = self.pose_on_first_free_surface(
            surfaces=self.world.get_semantic_annotations_by_type(location_type),
            placed_object=placed_object,
            robot_position=robot_position,
        )
        if free_pose is None:
            raise NoFreeSurface(surface_type=location_type, placed_object=placed_object)
        return free_pose

    def pose_on_table_in_room(
        self,
        *,
        room_type: type[Room],
        placed_object: HasRootBody,
        robot_position: Point3,
    ) -> Pose:
        """
        :param room_type: The kind of room to put the object down in.
        :param placed_object: The object to put down.
        :param robot_position: Where the robot is, see :meth:`pose_on_first_free_surface`.
        :return: A pose on the first table in the room where the object fits, as
            :meth:`pose_on_first_free_surface` samples it.
        :raises NoFreeTableInRoom: If no table in the room has space for the object.
        """
        free_pose = self.pose_on_first_free_surface(
            surfaces=find_objects_in_room(
                object_type=Table, room_type=room_type, world=self.world
            ),
            placed_object=placed_object,
            robot_position=robot_position,
        )
        if free_pose is None:
            raise NoFreeTableInRoom(room_type=room_type, placed_object=placed_object)
        return free_pose

    def pose_on_first_free_surface(
        self,
        *,
        surfaces: list[HasSupportingSurface],
        placed_object: HasRootBody,
        robot_position: Point3,
    ) -> Pose | None:
        """
        :param surfaces: The surfaces to put the object down on, in order of preference.
        :param placed_object: The object to put down.
        :param robot_position: Where the robot is.
        :return: Of the sampled poses where ``placed_object`` fits without touching other
            objects and keeps :attr:`edge_margin` from the edge, the one closest to the
            middle of the edge facing ``robot_position``, on the first of ``surfaces``
            that has one; ``None`` if none has.
        """
        for surface in surfaces:
            sampled_points = surface.sample_points_from_surface(
                body_to_sample_for=placed_object
            )
            if not sampled_points:
                continue
            placeable_area = self.placeable_area(
                surface=surface, placed_object=placed_object
            )
            free_points = [
                point for point in sampled_points if placeable_area.contains(point)
            ]
            if not free_points:
                continue
            surface_frame = free_points[0].reference_frame
            surface_P_edge_middle = self.world.transform(
                self.middle_of_edge_facing(
                    area=placeable_area, position=robot_position
                ),
                surface_frame,
            )
            closest_point = min(
                free_points,
                key=lambda free_point: numpy.linalg.norm(
                    free_point.to_np()[:2] - surface_P_edge_middle.to_np()[:2]
                ),
            )
            return Pose(position=closest_point, reference_frame=surface_frame)
        return None

    def placeable_area(
        self, *, surface: HasSupportingSurface, placed_object: HasRootBody
    ) -> VolumetricBoundingBox:
        """
        :param surface: The surface to put ``placed_object`` down on.
        :param placed_object: The object to put down.
        :return: Where the center of ``placed_object`` may lie on ``surface`` for its
            footprint to keep :attr:`edge_margin` from the edge, in the surface's frame.
        """
        object_extents = placed_object.root.combined_mesh.extents
        clearance = object_extents[:2].max() / 2 + self.edge_margin
        surface_area = BoundingBoxCollection.from_shapes(
            surface.supporting_surface.area
        )
        surface_area.transform_all_shapes_to_own_frame()
        return surface_area.bounding_box().bloat(
            x_amount=-clearance, y_amount=-clearance, z_amount=object_extents[2]
        )

    def middle_of_edge_facing(
        self, *, area: VolumetricBoundingBox, position: Point3
    ) -> Point3:
        """
        :param area: An area on a surface, in the surface's frame.
        :param position: Where the robot is.
        :return: The middle of the edge of ``area`` that faces ``position``, the one
            ``position`` lies furthest beyond relative to the size of ``area``.
        """
        area_frame = area.origin.reference_frame
        area_P_position = self.world.transform(position, area_frame)
        center = area.center
        x_beyond = (float(area_P_position.x) - float(center.x)) / area.depth
        y_beyond = (float(area_P_position.y) - float(center.y)) / area.width
        if abs(x_beyond) >= abs(y_beyond):
            edge_x = area.max_x if x_beyond > 0 else area.min_x
            return Point3(x=edge_x, y=center.y, z=center.z, reference_frame=area_frame)
        edge_y = area.max_y if y_beyond > 0 else area.min_y
        return Point3(x=center.x, y=edge_y, z=center.z, reference_frame=area_frame)


# %% Mapping each kind of step to an action


@dataclass(kw_only=True)
class ActionMapper:
    """
    Creates the action the robot performs for each kind of step of a generated plan.
    """

    context: StatechartContext
    """
    The context of the plan the actions run in.
    """

    obstacle_clearance: float = 0.25
    """
    How much further than its radius the base keeps away from the furniture while it
    drives between the steps of the plan, in meters.
    """

    @property
    def robot(self) -> AbstractRobot:
        """
        :return: The robot of the plan.
        """
        return self.context.require_extension(extension_type=RobotAccess).robot

    @property
    def arm(self) -> Arm:
        """
        :return: The arm the robot manipulates with: its first one.
        """
        return self.robot.all_arms[0]

    @property
    def instruction_giver(self) -> Human:
        """
        :return: The person who gave the instruction.
        """
        return self.context.require_extension(extension_type=InstructionGiver).person

    def create_saying(self, *, text: str | None) -> TalkingAction:
        """
        :param text: What the step says.
        :return: The robot saying ``text``.
        :raises MissingActionArgument: If the step says nothing.
        """
        if text is None:
            raise MissingActionArgument(action=ActionType.SAY, argument=PayloadKey.TEXT)
        return TalkingAction(speaking_text=text)

    def create_navigation(
        self, *, location: SemanticAnnotation | None
    ) -> NavigateToPlaceAction:
        """
        :param location: The place the step goes to.
        :return: Driving to a free spot for the robot at ``location``.
        :raises MissingActionArgument: If the step names no place.
        """
        if location is None:
            raise MissingActionArgument(
                action=ActionType.NAVIGATE, argument=PayloadKey.LOCATION
            )
        return NavigateToPlaceAction(
            place=self.place_with_body(location=location),
            obstacle_clearance=self.obstacle_clearance,
        )

    def create_pick_up(
        self, *, named_object: HasRootBody | None
    ) -> ApproachAndPickUpAction:
        """
        :param named_object: The object the step picks up.
        :return: Picking ``named_object`` up where it stands once the robot is close.
        """
        return ApproachAndPickUpAction(
            graspable=self.carried_object(
                action_type=ActionType.PICK_UP, named_object=named_object
            ),
            arm=self.arm,
            obstacle_clearance=self.obstacle_clearance,
        )

    def create_placing(
        self,
        *,
        named_object: HasRootBody | None,
        location_type: type[SemanticAnnotation] | None,
        location: SemanticAnnotation | None,
    ) -> ApproachAndPlaceAction:
        """
        :param named_object: The object the step puts down.
        :param location_type: The kind of place the step names.
        :param location: The place the step puts the object down at.
        :return: Putting ``named_object`` down at a free spot at ``location``: on a
            surface, see :meth:`FreeSpaceFinder.placing_pose`, else on the floor where
            the robot would stand next to it.
        :raises MissingActionArgument: If the step names no place.
        """
        held_object = self.carried_object(
            action_type=ActionType.PLACE, named_object=named_object
        )
        if location is None:
            raise MissingActionArgument(
                action=ActionType.PLACE, argument=PayloadKey.LOCATION
            )
        if not isinstance(location, Room | HasSupportingSurface):
            return self.place_at(
                held_object=held_object,
                target_location=NavigateToPlaceAction.free_standing_pose(
                    place=self.place_with_body(location=location),
                    robot=self.robot,
                    obstacle_clearance=self.obstacle_clearance,
                ).pose,
            )
        return self.place_at(
            held_object=held_object,
            target_location=FreeSpaceFinder(world=self.context.world).placing_pose(
                location_type=location_type,
                location=location,
                placed_object=held_object,
                robot_position=self.robot.root.global_pose.position,
            ),
        )

    def place_at(
        self, *, held_object: IsGraspable, target_location: Pose
    ) -> ApproachAndPlaceAction:
        """
        :param held_object: The object to put down, held by :attr:`arm`.
        :param target_location: Where to put the object down.
        :return: Carrying ``held_object`` to ``target_location`` and putting it down.
        """
        return ApproachAndPlaceAction(
            held_object=held_object,
            target_location=target_location,
            arm=self.arm,
            obstacle_clearance=self.obstacle_clearance,
        )

    def create_finding(
        self,
        *,
        object_type: type[SemanticAnnotation] | None,
        person: Human | None,
        room: Room | None,
    ) -> SearchRoomAction | FindPersonAction:
        """
        :param object_type: The kind of object the step looks for, if any.
        :param person: The person the step looks for, if any.
        :param room: The room to search for the object, if the step or the plan gives
            one.
        :return: Searching ``room``, else the first room an object of the kind stands
            in, for an object of the kind; else driving to the person, asking the
            perception to detect them if the context lets it.
        :raises NothingToFind: If the step looks for neither.
        :raises NoRoomToSearch: If no room is given and no object of the kind stands in
            one.
        """
        if object_type is not None:
            searched_room = room or next(
                (
                    object_room
                    for found_object in self.context.world.get_semantic_annotations_by_type(
                        object_type
                    )
                    if (object_room := find_the_room_of_an_object(found_object))
                    is not None
                ),
                None,
            )
            if searched_room is None:
                raise NoRoomToSearch(object_type=object_type)
            return SearchRoomAction(
                object_type=object_type,
                room=searched_room,
                obstacle_clearance=self.obstacle_clearance,
            )
        if person is None:
            raise NothingToFind()
        person_detection = self.context.get_extension(extension_type=PersonDetection)
        return FindPersonAction(
            person=person,
            detection=None if person_detection is None else person_detection.query,
            obstacle_clearance=self.obstacle_clearance,
        )

    def create_giving(self, *, person: Human | None) -> FindPersonAction:
        """
        .. warning:: The robot does not hand over what it is to give.

        :param person: The person the step gives something to.
        :return: Driving to ``person``, see :meth:`create_finding`.
        :raises MissingActionArgument: If the step names nobody.
        """
        if person is None:
            raise MissingActionArgument(
                action=ActionType.GIVE, argument=PayloadKey.PERSON
            )
        logging.getLogger(__name__).warning(
            "Handing over is not supported: the robot only drives to %s", person.name
        )
        return self.create_finding(object_type=None, person=person, room=None)

    def create_return_to_instruction_giver(self) -> FindPersonAction:
        """
        :return: Driving in front of :attr:`instruction_giver`, who needs no detecting.
        """
        return FindPersonAction(
            person=self.instruction_giver, obstacle_clearance=self.obstacle_clearance
        )

    @staticmethod
    def place_with_body(*, location: SemanticAnnotation) -> Room | HasRootBody:
        """
        :param location: The place a step names.
        :return: ``location``, which is a room or has a body to stand next to.
        :raises LocationWithoutBody: If ``location`` is neither.
        """
        if not isinstance(location, Room | HasRootBody):
            raise LocationWithoutBody(location=location)
        return location

    @staticmethod
    def carried_object(
        *, action_type: ActionType, named_object: HasRootBody | None
    ) -> IsGraspable:
        """
        :param action_type: The kind of action that picks up or puts down the object.
        :param named_object: The object the step names, if any.
        :return: ``named_object``, which the robot can grasp.
        :raises MissingActionArgument: If the step names no object.
        :raises ObjectNotGraspable: If the robot cannot grasp the object.
        """
        if named_object is None:
            raise MissingActionArgument(action=action_type, argument=PayloadKey.OBJECT)
        if not isinstance(named_object, IsGraspable):
            raise ObjectNotGraspable(named_object=named_object)
        return named_object


# %% Plans


@dataclass(kw_only=True)
class PlannedAction:
    """
    One step of a generated plan, as the command generator described it.
    """

    action: Action
    """
    What the robot does in this step.
    """

    text: str | None = None
    """
    What the robot says, for :attr:`ActionType.SAY`.
    """

    location: SemanticAnnotation | None = None
    """
    The named place the step goes to, places at, searches or looks at.
    """

    object_annotation: HasRootBody | None = None
    """
    The object the step picks up or places.
    """

    person: Human | None = None
    """
    The person the step looks for.
    """

    @property
    def room_type(self) -> type[Room] | None:
        """
        :return: The kind of room this step is performed in: the room it names, else the
            room of the place or object it names; ``None`` if it is performed wherever
            the robot already is.
        """
        if isinstance(self.location, Room):
            return type(self.location)
        for located in (self.location, self.object_annotation):
            if not isinstance(located, HasRootBody):
                continue
            room = find_the_room_of_an_object(located)
            return None if room is None else type(room)
        return None

    @classmethod
    def from_json(
        cls,
        *,
        data: dict[str, str],
        context: StatechartContext,
        room_gone_to: Room | None = None,
    ) -> Self:
        """
        :param data: One action of a generated plan.
        :param context: The context of the plan the action runs in, whose robot performs
            it in its world.
        :param room_gone_to: The room the plan sent the robot to before this action, in
            which a person is searched for if the action names no place, and an object
            if it names no room.
        :return: The action it describes.
        :raises MissingActionArgument: If the action lacks an argument its kind needs.
        :raises UnmappedActionType: If the robot cannot perform this kind of action.
        """
        action_name = data[PayloadKey.ACTION]
        if action_name not in ActionType:
            raise UnmappedActionType(action=action_name)
        action_type = ActionType(action_name)
        resolver = WorldReferenceResolver(world=context.world)
        location_name = data.get(PayloadKey.LOCATION)
        location_type = (
            None
            if location_name is None
            else SemanticAnnotationClassFinder().find_place(location_name)
        )
        location = (
            None
            if location_type is None
            else resolver.resolve_location(location_type=location_type)
        )
        object_name = data.get(PayloadKey.OBJECT)
        named_object = (
            resolver.resolve_object(
                object_name=object_name, action_type=action_type, location=location
            )
            if object_name is not None
            and action_type in (ActionType.PICK_UP, ActionType.PLACE)
            else None
        )
        person_description = data.get(PayloadKey.PERSON)
        person = (
            None
            if person_description is None
            else resolver.resolve_person(
                description=person_description,
                location=room_gone_to if location is None else location,
            )
        )
        text = data.get(PayloadKey.TEXT)

        mapper = ActionMapper(context=context)
        match action_type:
            case ActionType.SAY:
                action = mapper.create_saying(text=text)
            case ActionType.NAVIGATE:
                action = mapper.create_navigation(location=location)
            case ActionType.PICK_UP:
                action = mapper.create_pick_up(named_object=named_object)
            case ActionType.PLACE:
                action = mapper.create_placing(
                    named_object=named_object,
                    location_type=location_type,
                    location=location,
                )
            case ActionType.FIND:
                action = mapper.create_finding(
                    object_type=(
                        None
                        if object_name is None
                        else SemanticAnnotationClassFinder().find(object_name)
                    ),
                    person=person,
                    room=location if isinstance(location, Room) else room_gone_to,
                )
            case ActionType.GIVE:
                action = mapper.create_giving(person=person)
            case _:
                raise UnmappedActionType(action=action_name)

        return cls(
            action=action,
            text=text,
            location=action.room if isinstance(action, SearchRoomAction) else location,
            object_annotation=named_object,
            person=person,
        )


@dataclass(kw_only=True)
class GeneratedPlan:
    """
    The actions that carry out one task of a command.
    """

    actions: list[PlannedAction] = field(default_factory=list)
    """
    The actions in the order the robot performs them.
    """

    @property
    def room_gone_to(self) -> Room | None:
        """
        :return: The room the plan last sent the robot to, unless it has since gone to a
            place or object.
        """
        for planned_action in reversed(self.actions):
            if (
                isinstance(planned_action.location, Room)
                and planned_action.object_annotation is None
            ):
                return planned_action.location
            if (
                planned_action.location is not None
                or planned_action.object_annotation is not None
            ):
                return None
        return None

    @classmethod
    def from_json(
        cls, *, data: list[dict[str, str]], context: StatechartContext
    ) -> Self:
        """
        :param data: The steps of one generated plan.
        :param context: The context the plan runs in.
        :return: The plan of the actions the robot performs for them, see
            :meth:`add_step`.
        """
        plan = cls()
        for step in data:
            plan.add_step(step=step, context=context)
        return plan

    def add_step(self, *, step: dict[str, str], context: StatechartContext) -> None:
        """
        Append the actions the robot performs for one step. A step that names ``me``
        returns to the instruction giver, then only says what it says; a step finding
        something no class is named like looks at the furniture the plan went to.

        :param step: The step, which names a person only in the room the plan last went
            to unless it names a place.
        :param context: The context the plan runs in.
        """
        mapper = ActionMapper(context=context)
        giver = PersonReference.INSTRUCTION_GIVER
        if giver.is_named_in_step(step=step):
            self.return_to_instruction_giver(mapper=mapper)
            if step[PayloadKey.ACTION] != ActionType.SAY:
                return
            step = {key: value for key, value in step.items() if value != giver}
        elif self.finds_unknown_object(step=step):
            self.look_at_last_place(object_name=step[PayloadKey.OBJECT])
            return
        if (
            step[PayloadKey.ACTION] == ActionType.SAY
            and step.get(PayloadKey.TEXT) == SpokenText.RESULT
        ):
            search = next(
                (
                    action.action
                    for action in reversed(self.actions)
                    if isinstance(action.action, SearchRoomAction)
                ),
                None,
            )
            self.actions.append(
                PlannedAction(
                    action=(
                        ReportSearchResultAction(search=search)
                        if search is not None
                        else TalkingAction(speaking_text=SpokenText.NO_RESULT)
                    ),
                    text=SpokenText.RESULT,
                )
            )
            return
        planned_action = PlannedAction.from_json(
            data=step, context=context, room_gone_to=self.room_gone_to
        )
        if step[PayloadKey.ACTION] == ActionType.PICK_UP:
            graspable = planned_action.object_annotation
            search = mapper.create_finding(
                object_type=type(graspable),
                person=None,
                room=(
                    planned_action.location
                    if isinstance(planned_action.location, Room)
                    else self.room_gone_to or find_the_room_of_an_object(graspable)
                ),
            )
            if not (
                self.actions
                and isinstance(self.actions[-1].action, SearchRoomAction)
                and self.actions[-1].action.object_type is search.object_type
                and self.actions[-1].action.room is search.room
            ):
                self.actions.append(PlannedAction(action=search, location=search.room))
        self.actions.append(planned_action)

    @staticmethod
    def finds_unknown_object(*, step: dict[str, str]) -> bool:
        """
        :param step: One step of a generated plan.
        :return: Whether the step finds an object no class is named like, such as
            ``what``.
        """
        if step[PayloadKey.ACTION] != ActionType.FIND or PayloadKey.OBJECT not in step:
            return False
        finder = SemanticAnnotationClassFinder()
        object_name = step[PayloadKey.OBJECT]
        return not (
            finder.classes_named(object_name)
            or finder.concrete_classes_containing(object_name)
        )

    def look_at_last_place(self, *, object_name: str) -> None:
        """
        Append looking at the place the plan last named, if it has a body to look at.

        :param object_name: What the robot was to find there.
        """
        place = next(
            (
                planned_action.location
                for planned_action in reversed(self.actions)
                if planned_action.location is not None
            ),
            None,
        )
        logger = logging.getLogger(__name__)
        if not isinstance(place, HasRootBody):
            logger.warning("No furniture to look at for %r", object_name)
            return
        logger.warning(
            "Looking at %s for %r without recognizing objects", place.name, object_name
        )
        self.actions.append(
            PlannedAction(
                action=FaceAtAction(look_target=Pose(reference_frame=place.root)),
                location=place,
            )
        )

    def return_to_instruction_giver(self, *, mapper: ActionMapper) -> None:
        """
        Append driving back to the instruction giver, unless the plan just did.

        :param mapper: The mapper of the plan's steps.
        """
        giver = mapper.instruction_giver
        if (
            self.actions
            and self.actions[-1].person is giver
            and isinstance(self.actions[-1].action, FindPersonAction)
        ):
            return
        self.actions.append(self.planned_return_to_instruction_giver(mapper=mapper))

    def return_to_instruction_giver_before_report(
        self, *, mapper: ActionMapper
    ) -> None:
        """
        Insert driving back to the instruction giver at the end, before reporting
        :attr:`SpokenText.RESULT` if the plan ends with it.

        :param mapper: The mapper of the plan's steps.
        """
        reports_result = bool(self.actions) and (
            self.actions[-1].text == SpokenText.RESULT
        )
        self.actions.insert(
            len(self.actions) - int(reports_result),
            self.planned_return_to_instruction_giver(mapper=mapper),
        )

    @staticmethod
    def planned_return_to_instruction_giver(*, mapper: ActionMapper) -> PlannedAction:
        """
        :param mapper: The mapper of the plan's steps.
        :return: Driving back to the instruction giver, performed in the room they are
            in.
        """
        giver = mapper.instruction_giver
        return PlannedAction(
            action=mapper.create_return_to_instruction_giver(),
            location=find_the_room_of_an_object(giver),
            person=giver,
        )

    def to_command(
        self, *, instruction: str, fallback_room_types: set[type[Room]]
    ) -> Command:
        """
        :param instruction: The command as the operator spoke it.
        :param fallback_room_types: The kinds of room a plan that names no room may be
            performed in.
        :return: This plan as a command whose steps each hold the consecutive actions
            performed in one kind of room; an action performed wherever the robot
            already is joins the step around it, or the first step if it leads.
        """
        steps: list[Step] = []
        leading_actions: list[Action] = []
        for planned_action in self.actions:
            room_type = planned_action.room_type
            if steps and (room_type is None or steps[-1].rooms == {room_type}):
                steps[-1].actions.append(planned_action.action)
                continue
            if room_type is None:
                leading_actions.append(planned_action.action)
                continue
            steps.append(
                Step(
                    rooms={room_type},
                    actions=[*leading_actions, planned_action.action],
                )
            )
            leading_actions = []
        if leading_actions:
            steps.append(Step(rooms=fallback_room_types, actions=leading_actions))
        return Command(instruction=instruction, steps=steps)


@dataclass(kw_only=True)
class GeneratedCommand:
    """
    A spoken command together with the plans the command generator derived from it.
    """

    instruction: str
    """
    The command as the operator spoke it.
    """

    plans: list[GeneratedPlan]
    """
    One plan for each task of the command, in the order they were given.
    """

    @classmethod
    def from_json(
        cls, *, data: dict[str, Any], instruction: str, context: StatechartContext
    ) -> Self:
        """
        If only the instruction says ``me``, the robot returns to the instruction giver
        at the end, see :meth:`GeneratedPlan.return_to_instruction_giver_before_report`.

        :param data: The command generator's JSON payload.
        :param instruction: The command as the operator spoke it.
        :param context: The context of the plan the command runs in.
        :return: The command it describes.
        """
        steps_of_plans = data[PayloadKey.PLANS]
        command = cls(
            instruction=instruction,
            plans=[
                GeneratedPlan.from_json(data=steps, context=context)
                for steps in steps_of_plans
            ],
        )
        giver = PersonReference.INSTRUCTION_GIVER
        if (
            command.plans
            and giver.is_spoken_in(instruction=instruction)
            and not any(
                giver.is_named_in_step(step=step)
                for steps in steps_of_plans
                for step in steps
            )
        ):
            command.plans[-1].return_to_instruction_giver_before_report(
                mapper=ActionMapper(context=context)
            )
        return command
