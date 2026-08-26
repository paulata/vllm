# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for EPLB expert-load trace capture (``eplb_config.trace_dump``).

These exercise the real :meth:`EplbState._capture_trace_pass` and
:meth:`EplbState.dump_trace` with the EP collective stubbed, so they run on CPU
without a distributed init. Each test pins one of the silent-corruption traps
the capture path has to avoid:

* per-rank load is summed across EP ranks (an unsummed trace still passes a
  divisibility check while undercounting by 1/num_ranks)
* physical->logical folding is sliced to ``num_valid_physical_experts`` (an
  unsliced fold puts padding columns onto logical expert 0)
* only the main model is captured (drafter states would interleave entries
  with a different layer count)
* the JSON payload carries exactly ``load_history``, and rank!=0 writes nothing
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.config.parallel import EPLBConfig, ParallelConfig
from vllm.distributed.eplb.eplb_state import EplbState

NUM_LAYERS = 26  # DeepSeek-V2-Lite: 27 - first_k_dense_replace(1)
NUM_EXPERTS = 64  # n_routed_experts
TOPK = 6  # num_experts_per_tok
PER_TOKEN = NUM_LAYERS * TOPK  # 156 activations per token


def _model(num_logical=NUM_EXPERTS, num_layers=NUM_LAYERS):
    return SimpleNamespace(
        num_moe_layers=num_layers,
        num_logical_experts=num_logical,
        num_physical_experts=num_logical,
        num_redundant_experts=0,
    )


def _model_state(load_pass, p2l, model=None):
    return SimpleNamespace(
        model=model or _model(),
        expert_load_pass=load_pass,
        physical_to_logical_map=p2l,
        model_name="test-model",
    )


def _state(model_states, num_valid, trace_dump=None, world_size=1, rank=0):
    """An EplbState with just the fields the capture path touches."""
    st = EplbState.__new__(EplbState)
    st.model_states = model_states
    st.num_valid_physical_experts = num_valid
    st.trace_dump_path = trace_dump
    st.trace_buf = []
    st.trace_dumped = False
    st.trace_rearrangement_count = 0
    # Default high so tests opt in to incremental spilling explicitly; the
    # production default is 1 (flush every pass).
    st.trace_flush_every = 10**9
    st.trace_flushed_passes = 0
    st._trace_spill_fh = None
    st.expert_rearrangement_step = 7
    st.expert_rearrangement_step_interval = 20000
    st.expert_load_window_size = 20000
    st._ws, st._rank = world_size, rank
    return st


class _FakeGroup:
    """Stands in for ``get_ep_group().device_group``."""

    def __init__(self, world_size, rank):
        self._ws, self._rank = world_size, rank

    def size(self):
        return self._ws

    def rank(self):
        return self._rank


def _run_capture(st, world_size=1, rank=0, peer_contribution=None):
    """Call the real _capture_trace_pass with the EP collective stubbed.

    ``peer_contribution`` emulates what the other ranks add during all_reduce.
    """

    def fake_all_reduce(tensor, group=None):
        if peer_contribution is not None:
            tensor.add_(peer_contribution)
        return tensor

    with (
        patch(
            "vllm.distributed.eplb.eplb_state.get_ep_group",
            return_value=SimpleNamespace(device_group=_FakeGroup(world_size, rank)),
        ),
        patch("vllm.distributed.eplb.eplb_state.all_reduce", fake_all_reduce),
    ):
        st._capture_trace_pass()


def _identity_map(num_experts=NUM_EXPERTS, num_layers=NUM_LAYERS, width=None):
    row = torch.arange(width or num_experts)
    if width and width > num_experts:
        row = torch.cat(
            [
                torch.arange(num_experts),
                torch.zeros(width - num_experts, dtype=torch.long),
            ]
        )
    return row.unsqueeze(0).expand(num_layers, -1).contiguous()


def _load(tokens, num_experts=NUM_EXPERTS, num_layers=NUM_LAYERS, seed=0):
    """A load matrix consistent with `tokens` tokens routed to TOPK experts."""
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros(num_layers, num_experts, dtype=torch.int32)
    for layer in range(num_layers):
        for _ in range(tokens):
            pick = torch.randperm(num_experts, generator=g)[:TOPK]
            out[layer, pick] += 1
    return out


def test_capture_shape_and_activation_invariant():
    """Every captured entry is (layers, logical_experts) and totals 156/token."""
    lp = _load(tokens=8, seed=1)
    st = _state({"main": _model_state(lp, _identity_map())}, NUM_EXPERTS)
    _run_capture(st)

    assert len(st.trace_buf) == 1
    entry = st.trace_buf[0]
    assert entry.shape == (NUM_LAYERS, NUM_EXPERTS)
    total = int(entry.sum())
    assert total == 8 * PER_TOKEN
    assert total % PER_TOKEN == 0


def test_load_is_not_double_counted_across_ep_ranks():
    """expert_load_pass is ALREADY global, so the capture must not all-reduce.

    It is sized to num_physical_experts and the router records every physical
    expert on every rank (see EplbModelState's docstring). All-reducing would
    multiply every count by the rank count -- and the result still passes a
    divisibility check, so the only way to see it is to compare the trace's
    token total against what the benchmark reports. On a real 2-rank run that
    was 623786 trace tokens vs 321964 reported: 1.94x.
    """
    lp = _load(tokens=9, seed=2)
    st = _state({"main": _model_state(lp.clone(), _identity_map())}, NUM_EXPERTS)

    # peer_contribution would be added by an all_reduce; assert none happens by
    # making it huge -- if the capture reduces, the total explodes.
    _run_capture(st, world_size=2, peer_contribution=torch.full_like(lp, 1000))

    total = int(st.trace_buf[0].sum())
    assert total == 9 * PER_TOKEN, (
        f"expected {9 * PER_TOKEN} (this rank's already-global counts), got {total}"
    )
    assert total == int(lp.sum())


def test_all_reduce_is_not_called_during_capture():
    """Pin the absence of the collective directly."""
    lp = _load(tokens=3, seed=22)
    st = _state({"main": _model_state(lp, _identity_map())}, NUM_EXPERTS)

    calls = []

    def spy(tensor, group=None):
        calls.append(tensor)
        return tensor

    with (
        patch(
            "vllm.distributed.eplb.eplb_state.get_ep_group",
            return_value=SimpleNamespace(device_group=_FakeGroup(2, 0)),
        ),
        patch("vllm.distributed.eplb.eplb_state.all_reduce", spy),
    ):
        st._capture_trace_pass()

    assert calls == [], "capture must not all-reduce; the load is already global"


def test_fold_is_sliced_to_valid_physical_experts():
    """Padding columns must not fold onto logical expert 0.

    The map is zero-initialised beyond num_valid_physical_experts, so an
    unsliced scatter_add sends every padding column to logical 0.
    """
    n_valid, n_phys = NUM_EXPERTS, NUM_EXPERTS + 4
    p2l = _identity_map(width=n_phys)
    lp = torch.ones(NUM_LAYERS, n_phys, dtype=torch.int32)

    st = _state({"main": _model_state(lp, p2l)}, n_valid)
    _run_capture(st)

    entry = st.trace_buf[0]
    assert entry.shape == (NUM_LAYERS, NUM_EXPERTS)
    assert int(entry.sum()) == NUM_LAYERS * n_valid, "padding columns were counted"
    assert int(entry[0, 0]) == 1, "padding folded onto logical expert 0"


def test_redundant_replicas_fold_onto_their_logical_expert():
    """With redundancy the fold must sum replicas, conserving the total."""
    n_phys = NUM_EXPERTS + 8
    row = torch.cat([torch.arange(NUM_EXPERTS), torch.arange(8)])
    p2l = row.unsqueeze(0).expand(NUM_LAYERS, -1).contiguous()
    lp = _load(tokens=4, num_experts=n_phys, seed=4)

    model = _model()
    model.num_physical_experts = n_phys
    model.num_redundant_experts = 8
    st = _state({"main": _model_state(lp, p2l, model)}, n_phys)
    _run_capture(st)

    entry = st.trace_buf[0]
    assert entry.shape == (NUM_LAYERS, NUM_EXPERTS)
    assert int(entry.sum()) == int(lp.sum()), "folding must conserve total load"
    assert int(entry[0, 3]) == int(lp[0, 3]) + int(lp[0, NUM_EXPERTS + 3])


def test_only_main_model_is_captured():
    """A drafter state must not add a second entry per step."""
    main = _model_state(_load(tokens=3, seed=5), _identity_map())
    drafter_model = _model(num_layers=2)
    drafter = _model_state(
        _load(tokens=3, num_layers=2, seed=6),
        _identity_map(num_layers=2),
        drafter_model,
    )

    st = _state({"main": main, "drafter": drafter}, NUM_EXPERTS)
    _run_capture(st)

    assert len(st.trace_buf) == 1, "drafter state leaked into the trace"
    assert st.trace_buf[0].shape == (NUM_LAYERS, NUM_EXPERTS)


def test_capture_before_add_model_is_rejected():
    """num_valid_physical_experts is 0 until add_model runs."""
    st = _state({"main": _model_state(_load(1, seed=7), _identity_map())}, 0)
    with pytest.raises(AssertionError, match="before the model was registered"):
        _run_capture(st)


def _dump(st, path, world_size=1, rank=0):
    with patch(
        "vllm.distributed.eplb.eplb_state.get_ep_group",
        return_value=SimpleNamespace(device_group=_FakeGroup(world_size, rank)),
    ):
        st.dump_trace()


def test_dump_writes_exact_evaluator_format(tmp_path):
    """The trace must be {"load_history": [{"step", "logical_expert_load"}]} only.

    The ADRS evaluators key off this shape; extra keys are what our prefill
    tracers strip, so provenance goes in the sidecar instead.
    """
    out = tmp_path / "expert-load.json"
    st = _state(
        {"main": _model_state(_load(4, seed=8), _identity_map())},
        NUM_EXPERTS,
        trace_dump=str(out),
    )
    for _ in range(3):
        _run_capture(st)
    _dump(st, out)

    payload = json.loads(out.read_text())
    assert set(payload) == {"load_history"}
    hist = payload["load_history"]
    assert len(hist) == 3
    for i, e in enumerate(hist):
        assert set(e) == {"step", "logical_expert_load"}
        assert e["step"] == i  # contiguous from 0
        assert len(e["logical_expert_load"]) == NUM_LAYERS
        assert all(len(r) == NUM_EXPERTS for r in e["logical_expert_load"])

    meta = json.loads((tmp_path / "expert-load.json.meta.json").read_text())
    assert meta["num_passes"] == 3
    assert meta["rearrangements_during_capture"] == 0
    assert meta["trace_valid"] is True


def test_trace_survives_a_skipped_dump(tmp_path):
    """The capture must survive teardown paths that never call dump_trace().

    When the parent process dies first, workers exit via the death-pipe monitor
    and `worker.shutdown()` -- hence `dump_trace()` -- never runs. Observed on a
    real run: 800/800 requests served, 252k tokens generated, and zero trace
    written. Incremental spilling bounds that loss to the last partial chunk.
    """
    out = tmp_path / "spilled.json"
    st = _state(
        {"main": _model_state(_load(2, seed=20), _identity_map())},
        NUM_EXPERTS,
        trace_dump=str(out),
    )
    st.trace_flush_every = 2  # spill every 2 passes
    for _ in range(5):
        _run_capture(st)

    spill = tmp_path / "spilled.json.partial.jsonl"
    assert spill.exists(), "nothing was spilled during capture"
    assert len(spill.read_text().strip().split("\n")) == 4, "expected 2 chunks of 2"
    assert len(st.trace_buf) == 1, "the 5th pass is still buffered"

    # A later dump must assemble spill + buffer, in order, with no gaps.
    _dump(st, out)
    hist = json.loads(out.read_text())["load_history"]
    assert len(hist) == 5
    assert [e["step"] for e in hist] == [0, 1, 2, 3, 4]


def test_flush_every_defaults_to_one_pass():
    """The production default must be 1: any N > 1 loses up to N-1 tail passes.

    With N=500 a real run spilled exactly 9000 = 18x500 passes and came out
    13.7% short of the benchmark's reported tokens, because dump_trace() -- which
    would have flushed the remainder -- never ran.

    Read the default off the source rather than constructing a ParallelConfig,
    which requires a CUDA platform.
    """
    import inspect

    src = inspect.getsource(EplbState.__init__)
    assert 'os.environ.get("VLLM_EPLB_TRACE_FLUSH_EVERY", "1")' in src, (
        "flush_every default is no longer 1; a larger value silently drops the "
        "tail passes when dump_trace() is skipped"
    )


def test_truncated_spill_line_is_discarded(tmp_path):
    """A partial final line costs one pass, not the whole trace."""
    out = tmp_path / "trunc.json"
    st = _state(
        {"main": _model_state(_load(2, seed=21), _identity_map())},
        NUM_EXPERTS,
        trace_dump=str(out),
    )
    st.trace_flush_every = 1
    for _ in range(3):
        _run_capture(st)

    spill = tmp_path / "trunc.json.partial.jsonl"
    with open(spill, "a") as f:
        f.write("[[1, 2, 3")  # truncated write, as a SIGKILL would leave
    _dump(st, out)

    hist = json.loads(out.read_text())["load_history"]
    assert len(hist) == 3, "the truncated line must be dropped, the rest kept"
    assert all(len(e["logical_expert_load"]) == NUM_LAYERS for e in hist)


def test_dump_is_rank0_only_and_idempotent(tmp_path):
    """Every rank holds the same all-reduced data; only rank 0 may write."""
    out = tmp_path / "rank1.json"
    st = _state(
        {"main": _model_state(_load(2, seed=9), _identity_map())},
        NUM_EXPERTS,
        trace_dump=str(out),
    )
    _run_capture(st)
    _dump(st, out, world_size=2, rank=1)
    assert not out.exists(), "a non-zero EP rank wrote the trace"
    assert st.trace_buf == [], "non-writer rank must release its buffer"

    out0 = tmp_path / "rank0.json"
    st0 = _state(
        {"main": _model_state(_load(2, seed=10), _identity_map())},
        NUM_EXPERTS,
        trace_dump=str(out0),
    )
    _run_capture(st0)
    _dump(st0, out0)
    first = out0.read_text()
    _dump(st0, out0)  # second call must be a no-op
    assert out0.read_text() == first


def test_dump_flags_rearrangement_during_capture(tmp_path):
    """A rearrangement remaps placement mid-trace while leaving steps
    contiguous, so the sidecar is the only thing that can flag it."""
    out = tmp_path / "invalid.json"
    st = _state(
        {"main": _model_state(_load(2, seed=11), _identity_map())},
        NUM_EXPERTS,
        trace_dump=str(out),
    )
    _run_capture(st)
    st.trace_rearrangement_count = 2
    _dump(st, out)

    meta = json.loads((tmp_path / "invalid.json.meta.json").read_text())
    assert meta["rearrangements_during_capture"] == 2
    assert meta["trace_valid"] is False


def test_disabled_capture_is_a_noop(tmp_path):
    st = _state(
        {"main": _model_state(_load(2, seed=12), _identity_map())},
        NUM_EXPERTS,
        trace_dump=None,
    )
    _dump(st, tmp_path / "none.json")
    assert list(tmp_path.iterdir()) == []


def test_config_requires_window_ge_step_interval():
    """§1 gate: otherwise recording is limited to the last window_size steps
    before each rearrangement and the trace has holes."""
    with pytest.raises(ValueError, match="window_size >= step_interval"):
        EPLBConfig(window_size=1000, step_interval=3000, trace_dump="/tmp/t.json")

    ok = EPLBConfig(window_size=20000, step_interval=20000, trace_dump="/tmp/t.json")
    assert ok.trace_dump == "/tmp/t.json"
    # the gate only applies when tracing is on
    assert EPLBConfig(window_size=1000, step_interval=3000).trace_dump is None


def test_eplb_requires_two_ranks():
    """§0a: EPLB is rejected below 2 ranks -- a startup-time hard failure, and
    the reason DP=2/TP=2 is mandatory rather than a capacity choice.

    The platform check runs first, so on a non-CUDA host that error surfaces
    instead; accept either, since both are the same "EPLB refused to start".
    """
    with pytest.raises(ValueError) as exc:
        ParallelConfig(
            enable_eplb=True,
            enable_expert_parallel=True,
            tensor_parallel_size=1,
            data_parallel_size=1,
        )
    msg = str(exc.value)
    assert (
        "tensor_parallel_size or data_parallel_size" in msg
        or "only supported on CUDA devices" in msg
    ), msg


def test_eplb_requires_expert_parallel():
    """EPLB without expert parallelism is rejected (same validator block)."""
    with pytest.raises(ValueError) as exc:
        ParallelConfig(
            enable_eplb=True,
            enable_expert_parallel=False,
            tensor_parallel_size=2,
        )
    msg = str(exc.value)
    assert (
        "enable_expert_parallel must be True" in msg
        or "only supported on CUDA devices" in msg
    ), msg
