"""
Tests for the robot saying a sentence out loud.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

import pytest
from typing_extensions import Any

import coraplex.robot_plans.robot_specific_plan_transformations as transformations
from coraplex.datastructures.enums import SpeechMessageType, SpeechTopic
from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.core.talking import TalkingAction
from coraplex.robot_plans.robot_specific_plan_transformations import (
    SpeakThroughTheHSRVoice,
)
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from giskardpy.motion_statechart.ros2_nodes.topics import PublishOnStart
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World

# %% handing the sentence to the text-to-speech node


def test_talking_sends_the_sentence_to_the_text_to_speech_node() -> None:
    """
    Without adaptations, the sentence goes to the text-to-speech node as plain text.
    """
    sentence = "I will bring you the milk"

    (step,) = TalkingAction(speaking_text=sentence).create_steps()

    assert isinstance(step, PublishOnStart)
    assert step.topic_name == SpeechTopic.TEXT_TO_SAY
    assert step.msg.data == sentence


# %% speaking through the voice of the HSR


@dataclass(kw_only=True)
class VoiceMessageStandIn:
    """
    Stands in for the voice message of the HSR, whose package only the robot's ROS
    workspace provides.
    """

    ENGLISH = 1
    """
    The language code the message gives English.
    """

    language: int = 0
    """
    The language the sentence is said in.
    """

    sentence: str = ""
    """
    The sentence to say.
    """


@pytest.fixture
def voice_message_stand_in(monkeypatch: pytest.MonkeyPatch) -> type:
    """
    :return: The stand-in the message lookup of the transformations returns for
        :attr:`SpeechMessageType.HSR_VOICE`.
    """

    def stand_in_lookup(identifier: str) -> type:
        """
        :return: The stand-in, for the voice message only.
        """
        assert identifier == SpeechMessageType.HSR_VOICE
        return VoiceMessageStandIn

    monkeypatch.setattr(transformations, "get_message", stand_in_lookup)
    return VoiceMessageStandIn


def talking_of(*, robot_world: World, sentence: str) -> TalkingAction:
    """
    :param robot_world: A world holding one robot.
    :param sentence: What the robot says.
    :return: The robot saying ``sentence``, expanded into a statechart.
    """
    [robot] = robot_world.get_semantic_annotations_by_type(AbstractRobot)
    statechart = Statechart(
        context=StatechartContext.with_extensions(
            world=robot_world, extensions=[RobotAccess(robot=robot)]
        )
    )
    talking = TalkingAction(speaking_text=sentence)
    statechart.add_node(node=talking)
    return talking


def published_step(talking: TalkingAction) -> PublishOnStart[Any]:
    """
    :param talking: An expanded talking action.
    :return: Its step that publishes the sentence.
    """
    [step] = [node for node in talking.descendants if isinstance(node, PublishOnStart)]
    return step


def test_the_hsr_says_the_sentence_in_english_on_its_voice_topic(
    hsr_world_copy: World, voice_message_stand_in: type
) -> None:
    """
    The HSR's speech engine gets the sentence as an English voice message.
    """
    sentence = "I will bring you the milk"
    talking = talking_of(robot_world=hsr_world_copy, sentence=sentence)

    adaptation = SpeakThroughTheHSRVoice()
    assert adaptation.is_applicable(talking)
    adaptation.apply(talking)

    step = published_step(talking)
    assert step.topic_name == SpeechTopic.HSR_VOICE_REQUEST
    assert step.msg_type is voice_message_stand_in
    assert step.msg == voice_message_stand_in(
        language=voice_message_stand_in.ENGLISH, sentence=sentence
    )


def test_other_robots_keep_the_text_to_speech_node(
    apartment_world_pr2_copy_with_context: tuple[World, AbstractRobot, list[Any]],
) -> None:
    """
    Only the HSR speaks through its own voice; a PR2 keeps the text-to-speech node.
    """
    world, _, _ = apartment_world_pr2_copy_with_context
    talking = talking_of(robot_world=world, sentence="hello")

    assert not SpeakThroughTheHSRVoice().is_applicable(talking)
