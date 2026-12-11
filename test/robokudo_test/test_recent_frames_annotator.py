"""
Tests of keeping the camera frames of the last seconds across pipeline runs.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field, replace

import numpy as np
import pytest
from rclpy.duration import Duration

from robokudo.annotators.outputs import AnnotatorOutputPerPipelineMap
from robokudo.annotators.recent_frames_annotator import (
    CameraFrame,
    RecentFramesAnnotator,
    VideoViews,
)
from robokudo.cas import CASViews
from robokudo.pipeline import Pipeline
from robokudo.types.camera import CameraObservation
from robokudo.utils.tree import setup_with_descendants_on_behavior


# %% frame feed


@dataclass(kw_only=True)
class FrameFeed:
    """
    A pipeline that runs only a :class:`RecentFramesAnnotator`, given one camera frame
    per run.
    """

    annotator: RecentFramesAnnotator
    """
    The annotator under test.
    """

    observation: CameraObservation
    """
    Camera observation each frame is taken with, at its own acquisition time.
    """

    pipeline: Pipeline = field(default_factory=Pipeline)
    """
    Pipeline creating a new CAS for every frame.
    """

    def __post_init__(self) -> None:
        self.pipeline.add_child(self.annotator)
        setup_with_descendants_on_behavior(self.pipeline)

    def show_frame(
        self, *, seconds: float, depth_image: np.ndarray | None = None
    ) -> tuple[CameraFrame, ...]:
        """
        Run the annotator on a new CAS holding a frame taken at the given time.

        :param seconds: Acquisition time of the frame.
        :param depth_image: Depth image of the frame; a camera without depth sets none.
        :return: The recent frames the annotator put into the CAS.
        """
        self.pipeline.create_new_cas()
        cas = self.pipeline.cas
        cas.set(CASViews.COLOR_IMAGE, np.zeros((2, 2, 3), dtype=np.uint8))
        cas.set(CASViews.DEPTH_IMAGE, depth_image)
        cas.camera_observation = replace(
            self.observation,
            timestamp_nanoseconds=Duration(seconds=seconds).nanoseconds,
        )
        self.annotator.update()
        return cas.get(VideoViews.RECENT_FRAMES)

    def show_frames(self, *, seconds: list[float]) -> tuple[CameraFrame, ...]:
        """
        Show frames taken at the given times, in order.

        :return: The recent frames after the last frame.
        """
        recent_frames: tuple[CameraFrame, ...] = ()
        for acquisition_seconds in seconds:
            recent_frames = self.show_frame(seconds=acquisition_seconds)
        return recent_frames


def acquisition_nanoseconds(frames: tuple[CameraFrame, ...]) -> list[int]:
    """
    :return: The acquisition times of the frames, in their order.
    """
    return [frame.camera_observation.timestamp_nanoseconds for frame in frames]


def nanoseconds(seconds: list[float]) -> list[int]:
    """
    :return: The given times in nanoseconds.
    """
    return [Duration(seconds=time).nanoseconds for time in seconds]


@pytest.fixture
def feed(
    annotator_output_buffer: AnnotatorOutputPerPipelineMap,
    unposed_camera_observation: CameraObservation,
) -> FrameFeed:
    """
    Provide a feed into an annotator with its default parameters, registered for
    visualization output.
    """
    return FrameFeed(
        annotator=RecentFramesAnnotator(), observation=unposed_camera_observation
    )


# %% frame history


def test_frames_older_than_the_history_are_forgotten(
    feed: FrameFeed,
) -> None:
    """
    Only frames at most the frame history before the newest frame are kept, oldest
    first.
    """
    feed.annotator.descriptor.parameters.frame_history_seconds = 2.0

    recent_frames = feed.show_frames(seconds=[0.0, 1.0, 2.0, 3.0])

    assert acquisition_nanoseconds(recent_frames) == nanoseconds([1.0, 2.0, 3.0])


def test_default_frame_history_applies_without_configuration(
    feed: FrameFeed,
) -> None:
    """
    An annotator built without parameters keeps the default frame history.
    """
    history = RecentFramesAnnotator.Descriptor.Parameters().frame_history_seconds

    recent_frames = feed.show_frames(seconds=[0.0, history, history + 1.0])

    assert acquisition_nanoseconds(recent_frames) == nanoseconds(
        [history, history + 1.0]
    )


def test_earlier_frame_restarts_the_history(
    feed: FrameFeed,
) -> None:
    """
    A frame taken before the newest kept one, as when a recording starts over, replaces
    the history.
    """
    recent_frames = feed.show_frames(seconds=[5.0, 6.0, 1.0])

    assert acquisition_nanoseconds(recent_frames) == nanoseconds([1.0])


def test_frame_shown_twice_is_kept_once(
    feed: FrameFeed,
) -> None:
    """
    A frame with the acquisition time of the newest kept frame is not added again.
    """
    recent_frames = feed.show_frames(seconds=[1.0, 1.0])

    assert acquisition_nanoseconds(recent_frames) == nanoseconds([1.0])


def test_frames_closer_than_the_minimum_time_between_frames_are_skipped(
    feed: FrameFeed,
) -> None:
    """
    Of frames every quarter second, one per second is kept.
    """
    feed.annotator.descriptor.parameters.minimum_seconds_between_frames = 1.0

    recent_frames = feed.show_frames(
        seconds=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    )

    assert acquisition_nanoseconds(recent_frames) == nanoseconds([0.0, 1.0, 2.0])


# %% kept images


def test_kept_frame_is_unaffected_by_later_changes_to_the_cas(
    feed: FrameFeed,
) -> None:
    """
    Annotators that change the color image in place after this one do not change the
    kept frame.
    """
    recent_frames = feed.show_frame(seconds=0.0)
    shown_color_image = feed.pipeline.cas.get_copy(CASViews.COLOR_IMAGE)

    feed.pipeline.cas.get(CASViews.COLOR_IMAGE).fill(255)

    np.testing.assert_array_equal(recent_frames[0].color_image, shown_color_image)


@pytest.mark.parametrize("depth_image", [np.ones((2, 2), dtype=np.uint16), None])
def test_kept_frame_holds_the_depth_image_of_its_cas(
    feed: FrameFeed,
    depth_image: np.ndarray | None,
) -> None:
    """
    A frame keeps the depth image of its CAS, and none from a camera without depth.
    """
    recent_frames = feed.show_frame(seconds=0.0, depth_image=depth_image)

    np.testing.assert_equal(recent_frames[0].depth_image, depth_image)
