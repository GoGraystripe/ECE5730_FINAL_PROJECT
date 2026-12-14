"""The exported C inference must pick the same expert and move as PyTorch."""
import shutil
import subprocess
from pathlib import Path

import pytest

from pongml.split.export import export

RUN = Path(__file__).resolve().parents[1] / "runs" / "split" / "B_w4_s2"
C_SRC = Path(__file__).resolve().parents[1] / "c"


@pytest.mark.skipif(shutil.which("gcc") is None or not (RUN / "model.pt").exists(),
                    reason="needs gcc and the B_w4_s2 checkpoint")
def test_c_matches_torch(tmp_path):
    for f in ("moe.c", "moe.h", "moe_input.c", "moe_input.h", "test_moe.c"):
        shutil.copy(C_SRC / f, tmp_path / f)
    export(RUN, out_dir=tmp_path, games=2, frames=300)
    exe = tmp_path / "test_moe"
    subprocess.run(["gcc", "-O2", "-std=c99", "-Wall", "-Werror", "-o", str(exe),
                    "test_moe.c", "moe.c", "moe_input.c", "-lm"], cwd=tmp_path, check=True)
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
