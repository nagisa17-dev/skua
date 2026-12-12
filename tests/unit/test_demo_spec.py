from __future__ import annotations

from pathlib import Path

from skua.generate.matrix import expand
from skua.generate.spec import load_spec


def test_demo_spec_loads_and_expands_deterministically():
    spec_path = Path(__file__).resolve().parents[2] / "specs" / "demo.yaml"
    spec = load_spec(spec_path)
    assert spec.name == "mock-demo"
    assert spec.workflow == "sdxl_txt2img"

    planned_a = expand(spec)
    planned_b = expand(spec)
    assert len(planned_a) > 0
    assert [p.seed for p in planned_a] == [p.seed for p in planned_b]

    seqs = [p.seq for p in planned_a]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == len(seqs)
