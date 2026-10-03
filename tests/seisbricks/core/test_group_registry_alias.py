"""``GroupOpRegistry`` の別名 (alias) 機構 (plan40 §9 T1-1).

旧 ``op_id`` を保存したプロジェクトを開けるようにするための仕組み。
別名はツール一覧 (``__iter__`` / ``__len__``) には出てはならない —— 出ると
``Surface Wave Inversion`` が二重に見える (plan40 §12 G1 と同種のリスク)。
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from src.seisbricks.core.ops.group_registry import GroupOpRegistry
from src.seisbricks.core.ops.ports import PortSpec


class Params(BaseModel):
    pass


class DummyOp:
    op_id = "group.dummy"
    display_name = "Dummy"
    param_schema = Params
    cost_hint = "light"
    input_ports: dict[str, PortSpec] = {}
    output_type = "shot_gather"
    stages = ()

    def run_stage(self, stage_id, params, stage_params, upstream, ctx):
        raise NotImplementedError


class OtherOp:
    op_id = "group.other"
    display_name = "Other"
    param_schema = Params
    cost_hint = "light"
    input_ports: dict[str, PortSpec] = {}
    output_type = "shot_gather"
    stages = ()

    def run_stage(self, stage_id, params, stage_params, upstream, ctx):
        raise NotImplementedError


def test_get_resolves_aliases_to_the_registered_op():
    registry = GroupOpRegistry()
    op = DummyOp()

    registry.register(op, aliases=("group.legacy_a", "group.legacy_b"))

    assert registry.get("group.legacy_a") is op
    assert registry.get("group.legacy_b") is op
    assert registry.get("group.dummy") is op


def test_aliases_do_not_appear_in_iter_or_len():
    registry = GroupOpRegistry()
    op = DummyOp()
    registry.register(op, aliases=("group.legacy_a", "group.legacy_b"))

    assert list(registry) == [op]
    assert len(registry) == 1


def test_aliases_are_visible_via_contains():
    registry = GroupOpRegistry()
    op = DummyOp()
    registry.register(op, aliases=("group.legacy_a",))

    assert "group.legacy_a" in registry
    assert "group.dummy" in registry
    assert "group.unknown" not in registry


def test_alias_colliding_with_a_real_op_id_raises():
    registry = GroupOpRegistry()
    registry.register(DummyOp())

    with pytest.raises(ValueError):
        registry.register(OtherOp(), aliases=("group.dummy",))


def test_unknown_op_id_still_raises_key_error():
    registry = GroupOpRegistry()
    registry.register(DummyOp(), aliases=("group.legacy_a",))

    with pytest.raises(KeyError):
        registry.get("group.does_not_exist")
