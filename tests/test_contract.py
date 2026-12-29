from importlib.resources import as_file, files
from pathlib import Path

import pytest
from grpc_tools import protoc

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("name", ["externalscaler_pb2.py", "externalscaler_pb2.pyi", "externalscaler_pb2_grpc.py"])
def test_stubs_are_up_to_date(name: str, tmp_path: Path) -> None:
    with as_file(files("grpc_tools") / "_proto") as well_known:
        failed = protoc.main(
            [
                "protoc",
                f"-I{well_known}",
                f"-Itoken_backlog_scaler={ROOT}/proto",
                f"--python_out={tmp_path}",
                f"--pyi_out={tmp_path}",
                f"--grpc_python_out={tmp_path}",
                f"{ROOT}/proto/externalscaler.proto",
            ]
        )
    assert not failed
    committed = ROOT / "src/token_backlog_scaler" / name
    assert committed.read_text() == (tmp_path / "token_backlog_scaler" / name).read_text()
