"""
Loading the modules of the HSR MuJoCo demo, whose folder is not a package, in tests.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

# %% loading a demo module


def load_hsr_demo(file_name: str) -> ModuleType:
    """
    :param file_name: The file of a module in the folder of the HSR MuJoCo demo.
    :return: The module, named after its file and executed with the demo's folder on
        the path, so the demo modules it imports are found. It is registered in
        :data:`sys.modules` only while it is executed.
    """
    folder = (
        Path(__file__).parents[2] / "coraplex" / "demos" / "coraplex_hsr_mujoco_demo"
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(folder))
        specification = importlib.util.spec_from_file_location(
            Path(file_name).stem, folder / file_name
        )
        module = importlib.util.module_from_spec(specification)
        patch.setitem(sys.modules, specification.name, module)
        specification.loader.exec_module(module)
    return module
