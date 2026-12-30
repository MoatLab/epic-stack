# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import re
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_example(page, tmp_path, monkeypatch):
    markdown = (ROOT / page).read_text()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").symlink_to(ROOT / "config", target_is_directory=True)
    script = tmp_path / "build/example.py"
    script.parent.mkdir()
    script.write_text("\n".join(re.findall(r"```python\n(.*?)```", markdown, re.S)))
    return runpy.run_path(str(script))


def test_runtime(tmp_path, monkeypatch, capsys):
    run_example("docs/runtime.md", tmp_path, monkeypatch)
    assert capsys.readouterr().out.splitlines() == [
        "1 1", "2 1", "2 1", "2", "3", "[3]", "41 42", "64 512.0", "64 1024.0"
    ]


def test_tutorial(tmp_path, monkeypatch):
    example = run_example("docs/tutorial.md", tmp_path, monkeypatch)
    assert example["count"] == example["matches"] == 90_000
    out = tmp_path / "build/count_above"
    assert "read(transfer)" in (out / "arm/schedule.mlir").read_text()
    for n, read in [(1_000_000, "page"), (50_000, "transfer")]:
        ir = (out / str(n) / "schedule.mlir").read_text()
        assert f"read({read})" in ir


def test_hybrid_recsys(tmp_path, monkeypatch):
    dense = run_example("docs/compiler.md", tmp_path, monkeypatch)["result"].ir_at("schedule")
    assert dense.count("num_workers(32) read(page)") == 2
    assert " packs(" not in dense


def test_hybrid_recsys_packing(tmp_path, monkeypatch):
    example = run_example("docs/scheduling.md", tmp_path, monkeypatch)
    assert " packs(" not in example["dense"].ir_at("schedule")
    sparse = example["sparse"]
    assert " packs(" in sparse.ir_at("schedule")
    assert "epic.merge_sparse" in sparse.ir_at("flash")


def test_mqa(tmp_path, monkeypatch):
    run_example("docs/machine.md", tmp_path, monkeypatch)
    for channels, unit in ((8, "npu"), (16, "nfp"), (32, "nfp")):
        plan = (tmp_path / f"build/csd-{channels}ch-mqa/schedule.mlir").read_text()
        products = [line for line in plan.splitlines() if "linalg.matmul" in line]
        assert len(products) == 2
        assert all(f'epic.placement = "{unit}"' in line for line in products)
