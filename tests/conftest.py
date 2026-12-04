import importlib.util
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE.parents[1]))


@pytest.fixture(scope="session")
def nodes():
    # the clone folder name is not always importable (deeh0pe-flashvsr-plus), load the package under a fixed name
    if "flashvsr_plus" not in sys.modules:
        spec = importlib.util.spec_from_file_location("flashvsr_plus", PACKAGE / "__init__.py", submodule_search_locations=[str(PACKAGE)])
        module = importlib.util.module_from_spec(spec)
        sys.modules["flashvsr_plus"] = module
        spec.loader.exec_module(module)
    return importlib.import_module("flashvsr_plus.nodes")
