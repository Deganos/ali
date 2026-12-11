"""
Camera frames of the last seconds, kept across pipeline runs for analyses of image
sequences.
"""

from __future__ import annotations

# %% Imports
from collections import deque
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from py_trees.common import Status
from rclpy.duration import Duration

from robokudo.annotators.core import BaseAnnotator
from robokudo.cas import CASViews
from robokudo.types.camera import CameraObservation


# %% CAS views


class VideoViews(StrEnum):
    """
    CAS views holding image sequences instead of the single frame of a CAS.
    """

    RECENT_FRAMES = "recent_frames"
    """
    The kept frames as a tuple of :class:`CameraFrame`, oldest first.
    """


# %% camera frames


@dataclass(kw_only=True, frozen=True)
class CameraFrame:
    """
    The images of one perception frame together with the camera state they were taken
    in.
    """

    color_image: np.ndarray
    """
    Color image of the frame.
    """

    depth_image: np.ndarray | None
    """
    Depth image of the frame, or ``None`` for a camera without depth.
    """

    camera_observation: CameraObservation
    """
    Camera, sampled pose and acquisition time of the frame.
    """


# %% recent frames


class RecentFramesAnnotator(BaseAnnotator):
    """
    Keep the camera frames of the last seconds and put them into every CAS under
    :attr:`VideoViews.RECENT_FRAMES`.

    Time is the acquisition time of the frames, so recordings work as live cameras do.
    A frame acquired before the newest kept one starts the history over.

    .. warning::
       The :class:`~robokudo.annotators.storage.StorageWriter` cannot store the kept
       frames; place it before this annotator in a pipeline.
    """

    class Descriptor(BaseAnnotator.Descriptor):
        """
        Configuration of which frames are kept.
        """

        class Parameters:
            """
            How far back and how densely frames are kept.
            """

            def __init__(self) -> None:
                """
                Set every parameter to its default.
                """
                self.frame_history_seconds: float = 10.0
                """
                Age relative to the newest frame up to which frames are kept.
                """
                self.minimum_seconds_between_frames: float = 0.0
                """
                Shortest time between the acquisition of two kept frames; zero keeps
                every frame.
                """

    def __init__(
        self,
        name: str = "RecentFramesAnnotator",
        descriptor: RecentFramesAnnotator.Descriptor | None = None,
    ) -> None:
        """
        Start without kept frames.

        :param name: Name of the annotator in the behavior tree.
        :param descriptor: Parameters of the annotator; the defaults when omitted.
        """
        super().__init__(name=name, descriptor=descriptor)
        self.recent_frames: deque[CameraFrame] = deque()
        """
        The kept frames, oldest first.
        """

    def update(self) -> Status:
        """
        Keep the frame of the current CAS and put the kept frames into it, see
        :meth:`BaseAnnotator.update`.
        """
        cas = self.get_cas()
        observation = cas.require_camera_observation()
        if (
            self.recent_frames
            and observation.timestamp_nanoseconds < self.newest_frame_nanoseconds
        ):
            self.recent_frames.clear()
        if self.is_spaced_from_newest_frame(observation=observation):
            depth_image = cas.depth_image
            self.recent_frames.append(
                CameraFrame(
                    color_image=cas.get_copy(CASViews.COLOR_IMAGE),
                    depth_image=None if depth_image is None else depth_image.copy(),
                    camera_observation=observation,
                )
            )
            self.forget_frames_older_than_history()
        cas.set_ref(VideoViews.RECENT_FRAMES, tuple(self.recent_frames))
        return Status.SUCCESS

    @property
    def newest_frame_nanoseconds(self) -> int:
        """
        Acquisition time of the newest kept frame.
        """
        return self.recent_frames[-1].camera_observation.timestamp_nanoseconds

    def is_spaced_from_newest_frame(self, *, observation: CameraObservation) -> bool:
        """
        :return: Whether the observation was acquired after the newest kept frame by
            at least the minimum time between frames, or no frame is kept.
        """
        if not self.recent_frames:
            return True
        elapsed = observation.timestamp_nanoseconds - self.newest_frame_nanoseconds
        minimum = Duration(
            seconds=self.descriptor.parameters.minimum_seconds_between_frames
        ).nanoseconds
        return elapsed > 0 and elapsed >= minimum

    def forget_frames_older_than_history(self) -> None:
        """
        Drop the frames acquired more than the frame history before the newest one.
        """
        oldest_kept = (
            self.newest_frame_nanoseconds
            - Duration(
                seconds=self.descriptor.parameters.frame_history_seconds
            ).nanoseconds
        )
        while (
            self.recent_frames[0].camera_observation.timestamp_nanoseconds < oldest_kept
        ):
            self.recent_frames.popleft()
