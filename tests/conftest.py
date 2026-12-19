import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for entry in (str(ROOT), str(ROOT / "tests")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import car_render  # noqa: E402,F401  first, so its BLAS thread setting applies before NumPy loads
import pytest  # noqa: E402


@pytest.fixture(scope="session")
def fake_dataset(tmp_path_factory):
    import fake_nuscenes

    root = tmp_path_factory.mktemp("nuscenes")
    info = fake_nuscenes.write_dataset(root)
    info["root"] = root
    return info
