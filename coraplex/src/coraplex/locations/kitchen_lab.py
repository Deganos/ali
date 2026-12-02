"""
Placement of the kitchen lab model in its localization map.
"""

from __future__ import annotations

# %% map placement

from dataclasses import dataclass, field

from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix


@dataclass(kw_only=True)
class KitchenLabMap:
    """
    The kitchen model placement measured against the apartment master map.
    """

    scene_pose: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            x=0.44, y=0.14, yaw=-0.058
        )
    )
    """
    Pose fitted to the kitchen lab's walls in the apartment master laser map.
    """
