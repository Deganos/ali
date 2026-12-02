"""
Tests for the HSR tidying up the lab in kinematic simulation: the cereal goes onto the
cupboard's second last layer, the chips over the trash can and the milk to the table.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from types import ModuleType

import pytest
from semantic_digital_twin.robots.hsrb import HSRB
from typing_extensions import TYPE_CHECKING, Any, Iterator

from .hsr_demo_loading import load_hsr_demo

if TYPE_CHECKING:
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
    from semantic_digital_twin.world_description.world_entity import Body

pytestmark = pytest.mark.skipif(
    not HSRB.is_description_installed(),
    reason="The description of the HSR is not installed",
)

# %% one run of the demonstration


@dataclass(kw_only=True)
class TidyUpRun:
    """
    The tidy-up demonstration, run once in kinematic simulation.
    """

    demo: ModuleType
    """
    The module of the demonstration.
    """

    demonstration: Any
    """
    The demonstration that ran.
    """

    world: World
    """
    The world it tidied up.
    """

    def find_body(self, *, name: str) -> Body:
        """
        :param name: The name of an annotation of the scene.
        :return: The root body of the annotation.
        """
        return self.world.get_semantic_annotation_by_name(name).root

    def compute_bounding_box(self, *, name: str) -> VolumetricBoundingBox:
        """
        :param name: The name of an annotation of the scene.
        :return: The bounding box of the collision of the annotation's root body, in
            the world frame.
        """
        return (
            self.find_body(name=name)
            .collision.as_bounding_box_collection_in_frame(self.world.root)
            .bounding_box()
        )


@pytest.fixture(scope="module")
def tidy_up_run() -> Iterator[TidyUpRun]:
    """
    The tidy-up demonstration with its default scene, run once without a viewer, its
    module registered under its name while the tests run.
    """
    demo = load_hsr_demo("demo_lab_tidy_up.py")
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, demo.__name__, demo)
        demonstration = demo.LabTidyUpDemonstration(headless=True)
        world = demonstration.run()
        yield TidyUpRun(demo=demo, demonstration=demonstration, world=world)


# %% where everything ends up


def test_the_cereal_stands_on_the_second_last_layer_of_the_cupboard(
    tidy_up_run: TidyUpRun,
) -> None:
    """
    The cereal stands on the top of the layer the demonstration targets, within its
    edges.
    """
    layer = tidy_up_run.demonstration.find_target_layer(
        tidy_up_run.world.get_semantic_annotation_by_name(
            tidy_up_run.demo.SceneBody.CUPBOARD
        )
    )
    layer_box = layer.root.collision.as_bounding_box_collection_in_frame(
        tidy_up_run.world.root
    ).bounding_box()
    cereal_box = tidy_up_run.compute_bounding_box(
        name=tidy_up_run.demo.SceneBody.CEREAL
    )
    assert cereal_box.min_z == pytest.approx(layer_box.max_z, abs=0.01)
    assert layer_box.min_x <= cereal_box.min_x <= cereal_box.max_x <= layer_box.max_x
    assert layer_box.min_y <= cereal_box.min_y <= cereal_box.max_y <= layer_box.max_y


def test_the_chips_are_let_go_above_the_middle_of_the_trash_can(
    tidy_up_run: TidyUpRun,
) -> None:
    """
    The chips are let go over the middle of the trash can's opening, their bottom the
    demonstration's drop clearance above its rim.
    """
    world = tidy_up_run.world
    trash_can_name = tidy_up_run.demo.TidyUpBody.TRASH_CAN
    chips_name = tidy_up_run.demo.TidyUpBody.CHIPS
    trash_can_P_chips = world.transform(
        tidy_up_run.find_body(name=chips_name).global_pose,
        tidy_up_run.find_body(name=trash_can_name),
    )
    assert [float(trash_can_P_chips.x), float(trash_can_P_chips.y)] == pytest.approx(
        [0.0, 0.0], abs=0.01
    )
    assert tidy_up_run.compute_bounding_box(name=chips_name).min_z == pytest.approx(
        tidy_up_run.compute_bounding_box(name=trash_can_name).max_z
        + tidy_up_run.demonstration.drop_clearance,
        abs=0.01,
    )


def test_the_milk_stands_on_the_table_where_the_cereal_stood(
    tidy_up_run: TidyUpRun,
) -> None:
    """
    The milk stands on the top of the dining table, at the spot the demonstration sets
    it down on.
    """
    world = tidy_up_run.world
    table_name = tidy_up_run.demo.SceneBody.DINING_TABLE
    milk_name = tidy_up_run.demo.SceneBody.MILK
    milk_target = tidy_up_run.demonstration.milk_target
    table_P_milk = world.transform(
        tidy_up_run.find_body(name=milk_name).global_pose,
        tidy_up_run.find_body(name=table_name),
    )
    assert [float(table_P_milk.x), float(table_P_milk.y)] == pytest.approx(
        [milk_target.x, milk_target.y], abs=0.01
    )
    assert tidy_up_run.compute_bounding_box(name=milk_name).min_z == pytest.approx(
        tidy_up_run.compute_bounding_box(name=table_name).max_z, abs=0.01
    )
