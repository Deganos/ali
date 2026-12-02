"""
Tests for the robot saying a sentence out loud.
"""

from __future__ import annotations

import pytest
from rosidl_runtime_py.utilities import get_message

from coraplex.datastructures.enums import SpeechMessageType, SpeechTopic
from coraplex.robot_plans.actions.core.talking import TalkingAction
from giskardpy.motion_statechart.ros2_nodes.topics import PublishOnStart

pytest.importorskip(
    "tmc_voice_msgs", reason="The ROS workspace of the HSR is not sourced."
)

# %% handing the sentence to the robot's speech engine


def test_talking_sends_the_sentence_in_english_to_the_robots_speech_engine() -> None:
    """
    The sentence goes to the topic the HSR's speech engine says sentences from, as an
    English voice message.
    """
    sentence = "I will bring you the milk"
    voice_type = get_message(SpeechMessageType.VOICE)

    (step,) = TalkingAction(speaking_text=sentence).create_steps()

    assert isinstance(step, PublishOnStart)
    assert step.topic_name == SpeechTopic.TEXT_TO_SAY
    assert step.msg == voice_type(sentence=sentence, language=voice_type.ENGLISH)
