"""
The errors of the perception demos on the real HSR.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException

# %% speaking


@dataclass(kw_only=True)
class RobotSpeechUnavailable(DataclassException):
    """
    The robot's speech engine did not serve the action it says sentences through.
    """

    action_name: str
    """
    The name the speech engine serves its action under.
    """

    timeout: float
    """
    How long the action was waited for, in seconds.
    """

    def error_message(self) -> str:
        return (
            f"The robot's speech engine did not serve {self.action_name} within "
            f"{self.timeout} s."
        )

    def suggest_correction(self) -> str:
        return (
            "Check that the HSR's speech engine runs and that the demo runs on the "
            "robot's ROS domain."
        )
