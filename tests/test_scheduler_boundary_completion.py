# SPDX-License-Identifier: Apache-2.0
"""Exercise completed hybrid requests through durable prefix reuse."""

import concurrent.futures
import json
import logging
import math
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.qwen3_5 import Model, ModelArgs

import omlx.cache.prefix_cache as prefix_cache_module
import omlx.scheduler as scheduler_module
from omlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore
from omlx.cache.paged_cache import PagedCacheManager
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.cache.prefix_cache import RESTORE_BLOCKS_LOADED, BlockAwarePrefixCache
from omlx.patches.turboquant_attention import apply_turboquant_attention_patch
from omlx.request import Request, SamplingParams
from omlx.scheduler import (
    Scheduler,
    SchedulerConfig,
    _cache_base_sizes,
    _InflightStoreInfo,
)


def _tiny_hybrid_model():
    return Model(
        ModelArgs(
            model_type="qwen3_5",
            text_config=dict(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                full_attention_interval=2,
                vocab_size=32,
                linear_num_value_heads=2,
                linear_num_key_heads=2,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                linear_conv_kernel_dim=4,
                partial_rotary_factor=1.0,
            ),
        )
    )


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("total_tokens", [3, 4, 5])
def test_completed_hybrid_boundary_reuses_final_response(
    mock_tokenizer, tmp_path, split, total_tokens
):
    mx.random.seed(7)
    model = _tiny_hybrid_model()
    scheduler = Scheduler(
        model=model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4, gdn_ssd_split_enabled=split),
    )
    paged = PagedCacheManager(
        block_size=4, max_blocks=16, initial_blocks=16, model_name="tiny-qwen"
    )
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path / "cache",
        max_size_bytes=16 * 1024**2,
        expected_model_name="tiny-qwen",
        expected_num_layers=2,
        expected_block_size=4,
        expected_layer_cache_types=["ArraysCache", "KVCache"],
        gdn_ssd_split_enabled=split,
    )
    boundary = BoundarySnapshotSSDStore(tmp_path / "cache")
    prefix = BlockAwarePrefixCache(
        model=model,
        paged_cache_manager=paged,
        paged_ssd_cache_manager=ssd,
        gdn_ssd_split_enabled=split,
    )
    prefix.set_gdn_checkpoint_loader(boundary.load_file)
    scheduler.paged_cache_manager = paged
    scheduler.paged_ssd_cache_manager = ssd
    scheduler._boundary_snapshot_store = boundary
    scheduler.block_aware_cache = prefix
    generator = BatchGenerator(
        model,
        max_tokens=1,
        sampler=lambda logits: mx.zeros(logits.shape[:-1], dtype=mx.int32),
        stream=scheduler._stream,
    )
    scheduler.batch_generator = generator
    tokens = list(range(3, 3 + total_tokens - 1))
    request = Request(
        request_id="finished",
        prompt=tokens,
        sampling_params=SamplingParams(max_tokens=1),
    )
    scheduler.add_request(request)
    scheduler.waiting.clear()
    scheduler.running[request.request_id] = request
    uid = generator.insert([tokens])[0]
    scheduler.request_id_to_uid[request.request_id] = uid
    scheduler.uid_to_request_id[uid] = request.request_id

    try:
        for _ in range(5):
            _, responses = generator.next()
            if responses:
                break
        assert responses[0].finish_reason == "length"
        assert responses[0].prompt_cache[-1].offset == total_tokens
        assert generator.extract_cache([uid]) == {}
        _, finished = scheduler._process_batch_responses(responses)
        assert finished == {request.request_id}
        scheduler._cleanup_finished(finished)
        for future in list(scheduler._inflight_store_futures.values()):
            future.result(timeout=10)
        scheduler._drain_pending_async_removes()

        extended = tokens + [0, 9, 10]
        table, remaining = prefix.fetch_cache("next", extended)
        # The generator prefilled directly, so no prefill tail was captured;
        # only an aligned completion boundary is reusable here. Unaligned
        # replies are not stored: the next turn renders them differently on
        # reasoning templates.
        if total_tokens % 4:
            assert table is None
            assert remaining == extended
        else:
            assert table is not None and table.num_tokens == total_tokens
            if split:
                sidecars = list(
                    (tmp_path / "cache" / "_gdn_sidecars").rglob("*.safetensors")
                )
                assert len(sidecars) == 1
                with sidecars[0].open("rb") as checkpoint:
                    header_size = struct.unpack("<Q", checkpoint.read(8))[0]
                    header = json.loads(checkpoint.read(header_size))
                # KV comes from the paged blocks; completion checkpoints
                # must retain only recurrent state, like prefill checkpoints.
                assert "layer_0_state_0" in header
                assert "layer_0_state_1" in header
                assert not any(key.startswith("layer_1_") for key in header)
            restored = prefix.reconstruct_cache(table)
            assert restored is not None
            assert remaining == [9, 10]
            with mx.stream(scheduler._stream):
                warm_logits = model(mx.array([remaining]), cache=restored)
                cold_logits = model(mx.array([extended]), cache=model.make_cache())
                mx.eval(warm_logits, cold_logits)
            assert mx.allclose(warm_logits[:, -1], cold_logits[:, -1], atol=1e-4)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    "offsets,expected",
    [([None], False), ([5], False), ([4, 5], False), ([4], True)],
)
def test_completion_boundary_requires_known_consistent_positions(
    mock_model, mock_tokenizer, offsets, expected
):
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    scheduler._boundary_snapshot_required = True
    scheduler._on_prefill_boundary_snapshot = MagicMock()
    request = Request(
        request_id="finished",
        prompt=[3, 4, 5],
        sampling_params=SamplingParams(max_tokens=1),
    )
    request.prompt_token_ids = [3, 4, 5]
    request.num_prompt_tokens = 3
    request.output_token_ids = [6]
    cache = [
        SimpleNamespace(
            caches=[
                SimpleNamespace(offset=offset),
                SimpleNamespace(),
            ]
        )
        for offset in offsets
    ]

    scheduler._capture_finished_boundary_snapshot(request, cache)

    assert scheduler._on_prefill_boundary_snapshot.called is expected
    scheduler.shutdown()


@pytest.mark.parametrize("preserve_reasoning, expected", [(False, False), (True, True)])
def test_completion_boundary_counts_output_only_when_reasoning_is_preserved(
    mock_model, mock_tokenizer, preserve_reasoning, expected
):
    """With a think prefix the terminal boundary covers prompt + output only if the history keeps the reasoning."""
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    scheduler._boundary_snapshot_required = True
    scheduler._on_prefill_boundary_snapshot = MagicMock()
    request = Request(
        request_id="finished-think",
        prompt=[3, 4, 5],
        sampling_params=SamplingParams(max_tokens=1),
        preserve_reasoning=preserve_reasoning,
    )
    request.prompt_token_ids = [3, 4, 5]
    request.num_prompt_tokens = 3
    request.output_token_ids = [6]
    request.needs_think_prefix = True
    cache = [SimpleNamespace(caches=[SimpleNamespace(offset=4), SimpleNamespace()])]

    scheduler._capture_finished_boundary_snapshot(request, cache)

    assert scheduler._on_prefill_boundary_snapshot.called is expected
    scheduler.shutdown()


@pytest.mark.parametrize(
    "total_tokens,existing,expected",
    [
        (8, {}, True),
        (8, {3: object()}, True),
        (8, {8: object()}, False),
        (5, {}, False),
    ],
)
def test_completion_capture_ignores_older_tail_but_stays_aligned(
    mock_model, mock_tokenizer, total_tokens, existing, expected
):
    """A prefill tail below the end must not block the aligned completion capture."""
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    scheduler._boundary_snapshot_required = True
    scheduler._on_prefill_boundary_snapshot = MagicMock()
    request = Request(
        request_id="finished-tail",
        prompt=[3, 4, 5],
        sampling_params=SamplingParams(max_tokens=8),
    )
    request.prompt_token_ids = [3, 4, 5]
    request.num_prompt_tokens = 3
    request.output_token_ids = list(range(6, 6 + total_tokens - 3))
    scheduler._boundary_cache_snapshots[request.request_id] = dict(existing)
    cache = [
        SimpleNamespace(
            caches=[SimpleNamespace(offset=total_tokens), SimpleNamespace()]
        )
    ]

    scheduler._capture_finished_boundary_snapshot(request, cache)

    assert scheduler._on_prefill_boundary_snapshot.called is expected
    if expected:
        args = scheduler._on_prefill_boundary_snapshot.call_args.args
        kwargs = scheduler._on_prefill_boundary_snapshot.call_args.kwargs
        assert args[2] == total_tokens
        assert kwargs["source"] == "completion"
    scheduler.shutdown()


def _tiny_rotating_model():
    from mlx_lm.models.gemma3_text import Model, ModelArgs

    return Model(
        ModelArgs(
            model_type="gemma3_text",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=2,
            head_dim=16,
            vocab_size=32,
            num_key_value_heads=1,
            sliding_window=4,
            sliding_window_pattern=2,
            query_pre_attn_scalar=16,
        )
    )


def _run_through_scheduler(scheduler, tokens, marker, request_id, system_end=0):
    """Serve one request end to end: prefix lookup, prefill, decode, store."""
    request = Request(
        request_id=request_id,
        prompt=list(tokens),
        sampling_params=SamplingParams(max_tokens=1, temperature=0),
    )
    scheduler.add_request(request)
    request.generation_prompt_start = marker
    request.system_prefix_end = system_end
    for _ in range(50):
        scheduler.step()
        if request_id not in scheduler.requests:
            break
    for future in list(scheduler._inflight_store_futures.values()):
        future.result(timeout=30)
    scheduler._drain_pending_async_removes()
    return request


def _assert_restored_matches_cold(model, scheduler, prefix, tokens, expected_cached):
    table, remaining = prefix.fetch_cache("probe", tokens)
    assert table is not None and table.num_tokens == expected_cached
    restored = prefix.reconstruct_cache(table)
    assert restored is not None
    assert remaining == tokens[expected_cached:]
    with mx.stream(scheduler._stream):
        cache = model.make_cache()
        if scheduler._turboquant_kv_bits is None:
            cold = model(mx.array([tokens]), cache=cache)[:, -1]
        else:
            # TurboQuant blocks hold the quantized prefix.
            model(mx.array([tokens[:expected_cached]]), cache=cache)
            scheduler._apply_turboquant_kv_convert(cache)
            cold = model(mx.array([remaining]), cache=cache)[:, -1]
        warm = model(mx.array([remaining]), cache=restored)[:, -1]
        mx.eval(cold, warm)
    assert mx.allclose(warm, cold, atol=1e-4)
    prefix.release_cache("probe")


@pytest.mark.parametrize(
    "kind,split,chunked",
    [
        ("gdn", False, False),
        ("gdn", True, True),
        ("rotating", False, True),
    ],
)
def test_prefill_tail_reuse_matches_cold_forward(
    mock_tokenizer, tmp_path, monkeypatch, kind, split, chunked
):
    """Tail blocks stored by the scheduler restore the same state a cold forward
    produces, for GDN (embedded and sidecar) and rotating layouts on both
    prefill paths, across a repeat, an extended prompt, a second turn, and a
    request that shares only the system prefix."""
    mx.random.seed(7)
    if kind == "gdn":
        model = _tiny_hybrid_model()
        layer_types = ["ArraysCache", "KVCache"]
    else:
        model = _tiny_rotating_model()
        layer_types = ["RotatingKVCache", "KVCache"]
    scheduler = Scheduler(
        model=model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(
            paged_cache_block_size=4,
            prefill_step_size=4,
            gdn_ssd_split_enabled=split,
            chunked_prefill=chunked,
        ),
    )
    paged = PagedCacheManager(
        block_size=4, max_blocks=64, initial_blocks=64, model_name="tiny"
    )
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path / "cache",
        max_size_bytes=16 * 1024**2,
        expected_model_name="tiny",
        expected_num_layers=2,
        expected_block_size=4,
        expected_layer_cache_types=layer_types,
        gdn_ssd_split_enabled=split,
    )
    boundary = BoundarySnapshotSSDStore(tmp_path / "cache")
    prefix = BlockAwarePrefixCache(
        model=model,
        paged_cache_manager=paged,
        paged_ssd_cache_manager=ssd,
        gdn_ssd_split_enabled=split,
    )
    prefix.set_gdn_checkpoint_loader(boundary.load_file)
    scheduler.paged_cache_manager = paged
    scheduler.paged_ssd_cache_manager = ssd
    scheduler._boundary_snapshot_store = boundary
    scheduler.block_aware_cache = prefix

    try:
        # Ten tokens, marker at 7: the tail [4:7) precedes the "generation
        # prompt", the prefill then crosses the boundary at 8, and the one
        # generated token leaves the sequence off the grid. Without the
        # persists flag the boundary at 8 must not outrank the tail.
        first = list(range(3, 13))
        _run_through_scheduler(scheduler, first, 7, "turn-1")
        _assert_restored_matches_cold(model, scheduler, prefix, first, 7)
        _assert_restored_matches_cold(model, scheduler, prefix, first + [1, 2, 5], 7)

        # Second turn reuses the tail, then stores its own tail at the
        # prefill end (its marker is the last prefilled token).
        second = first + [1, 2, 5, 6]
        request = _run_through_scheduler(scheduler, second, 13, "turn-2")
        assert request.cached_tokens == 7
        _assert_restored_matches_cold(model, scheduler, prefix, second + [7, 8], 13)

        # Fan-out on a system prefix shorter than a block (a root tail), then
        # on one whose user turn crosses a boundary. The shared tail survives
        # the other conversation's later turns.
        for system in ([20, 21, 22], [20, 21, 22, 23, 24, 25]):
            n = len(system)
            other = system + [26, 27, 28, 29]
            _run_through_scheduler(
                scheduler, other, len(other) - 1, f"a-{n}", system_end=n
            )
            turn = system + [30, 31, 0, 29]
            for i, extra in enumerate(([], [9, 10, 11, 29], [12, 13, 14, 29])):
                turn = turn + extra
                request = _run_through_scheduler(
                    scheduler, turn, len(turn) - 1, f"b-{n}-{i}", system_end=n
                )
                if i == 0:
                    assert request.cached_tokens == n
            probe = system + [15, 16, 29]
            _assert_restored_matches_cold(model, scheduler, prefix, probe, n)

        # Questions on one document: the second leaves the stored prompt at
        # token 10, off the grid, and its prefill keeps a shared tail there.
        # The third resumes at it, not at the block boundary below.
        monkeypatch.setattr(Scheduler, "_JUNCTION_MIN_TOKENS", 2)
        document = list(range(40, 50))
        _run_through_scheduler(scheduler, document + [51, 52, 53, 29], 13, "question-1")
        request = _run_through_scheduler(
            scheduler, document + [60, 61, 62, 29], 13, "question-2"
        )
        assert request.cached_tokens == 8
        assert request.junction_end == 10
        request = _run_through_scheduler(
            scheduler, document + [70, 71, 72, 29], 13, "question-3"
        )
        assert request.cached_tokens == 10
        assert request.junction_end == 0
        table, remaining = prefix.fetch_cache("probe", document + [80, 81, 29])
        assert table is not None and table.num_tokens == 10
        assert remaining == [80, 81, 29]
        prefix.release_cache("probe")
    finally:
        scheduler.shutdown()


def _chunked_scheduler_rig(
    mock_tokenizer, tmp_path, kind, split=False, hot_cache_bytes=0
):
    """A chunked-prefill scheduler over a tiny model and a real paged SSD cache."""
    mx.random.seed(7)
    if kind == "gdn":
        model = _tiny_hybrid_model()
        layer_types = ["ArraysCache", "KVCache"]
    elif kind == "deepseek_v41":
        from test_deepseek_v41 import load_reference_weights, tiny

        from omlx.patches.deepseek_v41 import apply_patch
        from omlx.patches.deepseek_v41.language import LanguageModel

        apply_patch()
        model = LanguageModel(tiny())
        load_reference_weights(model)
        layer_types = ["DeepseekV41Cache"] * len(model.layers)
    else:
        model = _tiny_rotating_model()
        layer_types = ["RotatingKVCache", "KVCache"]
    scheduler = Scheduler(
        model=model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(
            paged_cache_block_size=4,
            prefill_step_size=4,
            chunked_prefill=True,
            gdn_ssd_split_enabled=split,
            hot_cache_max_size=hot_cache_bytes,
        ),
    )
    paged = PagedCacheManager(
        block_size=4, max_blocks=128, initial_blocks=128, model_name="tiny"
    )
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path / "cache",
        max_size_bytes=16 * 1024**2,
        hot_cache_max_bytes=hot_cache_bytes,
        expected_model_name="tiny",
        expected_num_layers=len(layer_types),
        expected_block_size=4,
        expected_layer_cache_types=layer_types,
        gdn_ssd_split_enabled=split,
    )
    boundary = BoundarySnapshotSSDStore(tmp_path / "cache")
    prefix = BlockAwarePrefixCache(
        model=model,
        paged_cache_manager=paged,
        paged_ssd_cache_manager=ssd,
        gdn_ssd_split_enabled=split,
    )
    prefix.set_gdn_checkpoint_loader(boundary.load_file)
    scheduler.paged_cache_manager = paged
    scheduler.paged_ssd_cache_manager = ssd
    scheduler._boundary_snapshot_store = boundary
    scheduler.block_aware_cache = prefix
    # The rig attaches the cache after construction, so add the async writer a
    # configured paged SSD cache would have.
    scheduler._store_cache_executor = ThreadPoolExecutor(max_workers=1)
    scheduler._get_stop_tokens = lambda: set()
    # Non-NAX hosts with 64 GB+ widen Qwen3.5 prefill chunks past these prompts.
    scheduler._qwen35_prefill_floor = 0
    # Fairness gates chunks on wall-clock decode time; a slow host would let the
    # decoding rows finish before the chunked prefill reaches its probe point.
    scheduler._decode_fairness = False
    return model, scheduler, prefix


@pytest.mark.parametrize(
    "kind,finish",
    [
        ("gdn", "cancel"),
        ("gdn", "parser_stop"),
        ("rotating", "cancel"),
        ("deepseek_v41", "parser_stop"),
    ],
)
def test_requeued_request_stores_each_output_token_once(
    mock_tokenizer, tmp_path, kind, finish
):
    from omlx.request import RequestStatus

    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, kind)
    requests = [
        Request(
            request_id=str(i),
            prompt=list(range(3 + i, 13 + i)),
            sampling_params=SamplingParams(max_tokens=32, temperature=0),
        )
        for i in range(2)
    ]
    request = requests[0]
    original_prompt = list(request.prompt)
    try:
        for row in requests:
            scheduler.add_request(row)
        for _ in range(100):
            scheduler.step()
            if min(row.num_output_tokens for row in requests) >= 3:
                break
        assert scheduler.request_memory_requeue() == 2
        for _ in range(100):
            scheduler.step()
            if request.num_output_tokens >= 14:
                break
        assert request.num_output_tokens == 14
        tokens = original_prompt + request.output_token_ids

        if finish == "cancel":
            scheduler.abort_request(request.request_id, keep_cache=True)
            scheduler.step()
        else:
            request.set_finished(RequestStatus.FINISHED_STOPPED)
            scheduler._cleanup_finished({request.request_id})
        for future in list(scheduler._inflight_store_futures.values()):
            future.result(timeout=30)
        scheduler._drain_pending_async_removes()
        assert request.request_id not in scheduler.requests
        _assert_restored_matches_cold(
            model, scheduler, prefix, tokens + [7, 8], len(tokens)
        )
    finally:
        scheduler.shutdown()
        scheduler.batch_generator = None


def test_memory_requeue_preserves_thinking_budget(mock_tokenizer, tmp_path):
    from omlx.api.thinking import ThinkingBudgetProcessor

    _, scheduler, _ = _chunked_scheduler_rig(mock_tokenizer, tmp_path, "gdn")

    def fixed_logits(tokens, logits):
        result = mx.full(logits.shape, float("-inf"))
        result[..., 7] = 0.0
        return result

    scheduler._build_sampler_and_processors = lambda params, request: (
        lambda logits: mx.argmax(logits, axis=-1),
        [fixed_logits, ThinkingBudgetProcessor([31], 9)],
    )
    requests = [
        Request(
            request_id=str(i),
            prompt=list(range(3 + i, 13 + i)),
            sampling_params=SamplingParams(max_tokens=24, temperature=0),
        )
        for i in range(2)
    ]
    streamed = {request.request_id: [] for request in requests}

    def step():
        for output in scheduler.step().outputs:
            streamed[output.request_id].extend(output.new_token_ids)

    try:
        for request in requests:
            scheduler.add_request(request)
        for _ in range(100):
            step()
            if min(request.num_output_tokens for request in requests) >= 5:
                break
        assert scheduler.request_memory_requeue() == 2
        for _ in range(200):
            step()
            if all(request.is_finished() for request in requests):
                break
        for request in requests:
            assert request.memory_requeues == 1
            assert streamed[request.request_id] == [7] * 8 + [31] + [7] * 15
            assert request.output_token_ids == streamed[request.request_id]
    finally:
        scheduler.shutdown()
        scheduler.batch_generator = None


@pytest.mark.parametrize("kind", ["gdn", "rotating"])
def test_memory_requeue_resumes_decode_from_stored_prefix(
    mock_tokenizer, tmp_path, kind
):
    """A memory requeue stores two decoding rows and a chunked prefill, resumes
    them from the paged SSD cache, and streams every token once with the
    original usage."""
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, kind)

    prompts = {
        "a": list(range(3, 13)),
        "b": list(range(4, 12)),
        "c": [5 + i % 20 for i in range(30)],
    }
    requests = {
        rid: Request(
            request_id=rid,
            prompt=list(tokens),
            sampling_params=SamplingParams(max_tokens=12, temperature=0),
        )
        for rid, tokens in prompts.items()
    }
    streamed = {rid: [] for rid in requests}
    finals = {}

    def step():
        for output in scheduler.step().outputs:
            streamed[output.request_id].extend(output.new_token_ids)
            if output.finished:
                finals[output.request_id] = output

    try:
        for rid in ("a", "b"):
            scheduler.add_request(requests[rid])
        for _ in range(100):
            step()
            if all(len(requests[rid].output_token_ids) >= 5 for rid in ("a", "b")):
                break
        scheduler.add_request(requests["c"])
        for _ in range(100):
            step()
            state = scheduler._prefill_states.get("c")
            if state is not None and _cache_base_sizes(state.cache) >= 8:
                break
        prefilled = _cache_base_sizes(scheduler._prefill_states["c"].cache)
        sent = {rid: len(r.output_token_ids) for rid, r in requests.items()}
        assert sent["c"] == 0

        assert scheduler.request_memory_requeue() == 3
        step()
        for rid, request in requests.items():
            assert request.memory_requeues == 1
            assert request.requeued_output_tokens == sent[rid]
            assert len(request.prompt_token_ids) == len(prompts[rid]) + sent[rid]
            resumed = request.prompt_token_ids
            # A decoding row keeps every full block but its last token; a
            # prefill keeps every block it finished.
            stored = (len(resumed) - 1) // 4 * 4 if sent[rid] else prefilled // 4 * 4
            _assert_restored_matches_cold(model, scheduler, prefix, resumed, stored)

        for _ in range(200):
            step()
            if len(finals) == len(requests):
                break
        for rid, request in requests.items():
            assert streamed[rid] == request.output_token_ids
            assert len(streamed[rid]) == 12
            assert finals[rid].prompt_tokens == len(prompts[rid])
            assert finals[rid].completion_tokens == 12
            assert finals[rid].cached_tokens == 0
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("kind", ["gdn", "rotating"])
def test_memory_requeue_stops_the_store_of_an_aborted_request(
    mock_tokenizer, tmp_path, kind, monkeypatch
):
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, kind)
    requests = {
        rid: Request(
            request_id=rid,
            prompt=list(range(start, start + 20)),
            sampling_params=SamplingParams(max_tokens=12, temperature=0),
        )
        for rid, start in (("a", 3), ("b", 4))
    }
    real_store = BlockAwarePrefixCache.store_cache
    checks = []

    def store(self, store_id, *args, should_stop=None, **kwargs):
        if should_stop is None:
            return real_store(self, store_id, *args, **kwargs)

        def stop():
            if store_id.startswith("a#"):
                checks.append(store_id)
                if len(checks) == 3:
                    scheduler.abort_request("a")
            return should_stop()

        return real_store(self, store_id, *args, should_stop=stop, **kwargs)

    monkeypatch.setattr(BlockAwarePrefixCache, "store_cache", store)
    try:
        for request in requests.values():
            scheduler.add_request(request)
        for _ in range(100):
            scheduler.step()
            if all(len(r.output_token_ids) >= 5 for r in requests.values()):
                break
        assert scheduler.request_memory_requeue() == 2
        scheduler.step()
        a = requests["a"].prompt_token_ids
        b = requests["b"].prompt_token_ids
        _assert_restored_matches_cold(model, scheduler, prefix, a, 8)
        _assert_restored_matches_cold(
            model, scheduler, prefix, b, (len(b) - 1) // 4 * 4
        )
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("kind", ["gdn", "rotating"])
def test_client_cancel_keeps_computed_prefix(mock_tokenizer, tmp_path, kind):
    """A client cancel stores a decoding row's prompt and a chunked prefill's
    progress for a resend; a cancel under memory pressure stores nothing."""
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, kind)
    prompts = {
        "decode": list(range(3, 13)),
        "pressure": list(range(14, 24)),
        "prefill": [5 + i % 9 for i in range(30)],
    }
    requests = {
        rid: Request(
            request_id=rid,
            prompt=list(tokens),
            sampling_params=SamplingParams(max_tokens=50, temperature=0),
        )
        for rid, tokens in prompts.items()
    }
    try:
        for rid in ("decode", "pressure"):
            scheduler.add_request(requests[rid])
        for _ in range(100):
            scheduler.step()
            if all(
                len(requests[r].output_token_ids) >= 3 for r in ("decode", "pressure")
            ):
                break
        scheduler.add_request(requests["prefill"])
        for _ in range(100):
            scheduler.step()
            state = scheduler._prefill_states.get("prefill")
            if state is not None and _cache_base_sizes(state.cache) >= 8:
                break
        prefilled = _cache_base_sizes(scheduler._prefill_states["prefill"].cache)

        scheduler.abort_request("decode", keep_cache=True)
        scheduler.abort_request("prefill", keep_cache=True)
        scheduler.step()
        scheduler._admission_paused = True
        scheduler.abort_request("pressure", keep_cache=True)
        scheduler.step()
        for future in list(scheduler._inflight_store_futures.values()):
            future.result(timeout=30)
        scheduler._drain_pending_async_removes()
        assert not scheduler.requests

        table, _ = prefix.fetch_cache("probe-decode", prompts["decode"])
        assert table is not None and table.num_tokens >= 8
        prefix.release_cache("probe-decode")
        _assert_restored_matches_cold(
            model, scheduler, prefix, prompts["decode"], table.num_tokens
        )
        _assert_restored_matches_cold(
            model, scheduler, prefix, prompts["prefill"], prefilled // 4 * 4
        )
        table, _ = prefix.fetch_cache("probe-pressure", prompts["pressure"])
        assert table is None or table.num_tokens == 0
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    "kind,turboquant", [("gdn", False), ("rotating", False), ("gdn", True)]
)
def test_client_cancel_keeps_external_prefill_progress(
    mock_tokenizer, tmp_path, kind, turboquant
):
    """A cancel that lands inside the external prefill loop stores the blocks
    that loop finished, so a resend restores them. Under TurboQuant they are
    stored in the quantized decode layout."""
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, kind)
    scheduler.config.chunked_prefill = False
    if turboquant:
        apply_turboquant_attention_patch()
        scheduler._turboquant_kv_bits = 4.0
        assert scheduler.refresh_ssd_layer_signature() == [
            "ArraysCache",
            "TurboQuantKVCache",
        ]
    prompt = [5 + i % 9 for i in range(30)]
    scheduler.add_request(
        Request(
            request_id="external",
            prompt=list(prompt),
            sampling_params=SamplingParams(max_tokens=8, temperature=0),
        )
    )
    check_aborts = scheduler._check_pending_aborts_for_uids
    chunks = []

    def cancel_after_two_chunks(uids):
        chunks.append(len(uids))
        if len(chunks) == 2:
            scheduler.abort_request("external", keep_cache=True)
        return check_aborts(uids)

    scheduler._check_pending_aborts_for_uids = cancel_after_two_chunks
    try:
        for _ in range(10):
            scheduler.step()
            if "external" not in scheduler.requests:
                break
        for future in list(scheduler._inflight_store_futures.values()):
            future.result(timeout=30)
        scheduler._drain_pending_async_removes()
        assert len(chunks) == 2
        assert not scheduler.requests

        table, _ = prefix.fetch_cache("probe-external", prompt)
        assert table is not None and table.num_tokens >= 4
        prefix.release_cache("probe-external")
        _assert_restored_matches_cold(
            model, scheduler, prefix, prompt, table.num_tokens
        )
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("bypass", [False, True])
def test_cold_ssd_prefix_is_read_before_its_request_is_admitted(
    mock_tokenizer, tmp_path, monkeypatch, bypass
):
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, "gdn")
    monkeypatch.setattr(Scheduler, "_SSD_PREFETCH_MIN_BYTES", 1)
    release = threading.Event()
    warm_files = PagedSSDCacheManager.warm_files

    def held_warm_files(files, stop, skip_superseded_rotating):
        assert release.wait(30)
        return warm_files(files, stop, skip_superseded_rotating)

    monkeypatch.setattr(
        PagedSSDCacheManager, "warm_files", staticmethod(held_warm_files)
    )
    document = list(range(3, 16))
    try:
        _run_through_scheduler(scheduler, document, len(document) - 1, "store")
        assert scheduler.paged_ssd_cache_manager.wait_for_pending_writes(10)
        cached = Request(
            request_id="cached",
            prompt=document[:12] + [30, 31],
            sampling_params=SamplingParams(max_tokens=2, temperature=0),
        )
        other = Request(
            request_id="other",
            prompt=cached.prompt if bypass else [40, 41, 42, 43, 44],
            sampling_params=SamplingParams(max_tokens=2, temperature=0),
            bypass_prefix_cache=bypass,
        )
        scheduler.add_request(cached)
        scheduler.add_request(other)
        for _ in range(50):
            scheduler.step()
            if other.is_finished():
                break
        assert other.num_output_tokens == 2
        assert other.cached_tokens == 0
        assert [request.request_id for request in scheduler.waiting] == ["cached"]

        release.set()
        scheduler._ssd_prefetches["cached"].future.result(timeout=30)
        for _ in range(50):
            scheduler.step()
            if cached.is_finished():
                break
        assert cached.cached_tokens == 12
        assert cached.num_output_tokens == 2
    finally:
        release.set()
        scheduler.shutdown()


def test_waiter_restores_prefix_published_by_live_prefill(mock_tokenizer, tmp_path):
    model, scheduler, prefix = _chunked_scheduler_rig(
        mock_tokenizer, tmp_path, "gdn", split=True
    )
    prompt = list(range(3, 13))
    producer, waiter = (
        Request(
            request_id=rid,
            prompt=list(prompt),
            sampling_params=SamplingParams(max_tokens=2, temperature=0),
        )
        for rid in ("producer", "waiter")
    )
    try:
        scheduler.add_request(producer)
        scheduler.add_request(waiter)
        producer.generation_prompt_start = 8
        producer.system_prefix_end = 6
        for _ in range(50):
            scheduler.step()
            if waiter.request_id in scheduler._prefix_cache_prepared:
                break
        assert waiter.cached_tokens == 8
        assert producer.request_id in scheduler.running
        _assert_restored_matches_cold(model, scheduler, prefix, prompt, 8)

        for _ in range(50):
            scheduler.step()
            if not scheduler.requests:
                break
        for future in list(scheduler._inflight_store_futures.values()):
            future.result(timeout=30)
        scheduler._drain_pending_async_removes()
        _assert_restored_matches_cold(
            model, scheduler, prefix, prompt[:6] + [30, 31, 29], 6
        )
    finally:
        scheduler.shutdown()


def _admit_live_prefix_request(scheduler, rid, tokens, **options):
    request = Request(
        request_id=rid,
        prompt=tokens,
        sampling_params=SamplingParams(max_tokens=8),
        **options,
    )
    scheduler.add_request(request)
    scheduler._schedule_waiting()
    return request.cached_tokens


def test_live_prefix_extends_after_partial_store(mock_tokenizer, tmp_path):
    _, scheduler, _ = _chunked_scheduler_rig(
        mock_tokenizer, tmp_path, "gdn", split=True
    )
    scheduler.config.chunked_prefill = False
    pool = scheduler.paged_cache_manager
    prompt = list(range(3, 13))
    try:
        _admit_live_prefix_request(scheduler, "producer", prompt)
        held = pool.get_new_blocks(pool.free_blocks - 1)
        first = _admit_live_prefix_request(
            scheduler, "first", prompt, skip_cache_store=True
        )
        assert first == 4
        for block in held:
            pool.free_block(block.block_id)
        assert _admit_live_prefix_request(scheduler, "second", prompt) == 8
    finally:
        scheduler.shutdown()


def test_ready_prefix_used_during_turboquant_prefill(mock_tokenizer, tmp_path):
    _, scheduler, _ = _chunked_scheduler_rig(mock_tokenizer, tmp_path, "gdn")
    apply_turboquant_attention_patch()
    scheduler._turboquant_kv_bits = 4.0
    scheduler.refresh_ssd_layer_signature()
    common = list(range(3, 15))
    try:
        _admit_live_prefix_request(scheduler, "long", common + [5] * 56)
        _admit_live_prefix_request(scheduler, "ready", common[:8] + [22])
        scheduler._advance_chunked_prefills([], [])
        assert _admit_live_prefix_request(scheduler, "waiter", common + [25]) == 8
    finally:
        scheduler.shutdown()


def test_skip_cache_store_writes_no_boundary_snapshots(mock_tokenizer, tmp_path):
    _, scheduler, _ = _chunked_scheduler_rig(mock_tokenizer, tmp_path, "rotating")
    request = Request(
        request_id="no-store",
        prompt=list(range(3, 10)),
        sampling_params=SamplingParams(max_tokens=3, temperature=0),
        skip_cache_store=True,
    )
    try:
        scheduler.add_request(request)
        for _ in range(50):
            scheduler.step()
            if request.request_id not in scheduler.requests:
                break
        assert request.num_output_tokens == 3
        assert scheduler._boundary_snapshot_diagnostics.snapshot()["captures"] == 0
    finally:
        scheduler.shutdown()


# Hot-cache promotion on: SSD block loads read their data, so restores slice.
_HOT = 64 * 1024**2


def _chunk_test_tokens(count):
    # The tiny models have 32 token ids; keep clear of 0-2.
    return [3 + i % 28 for i in range(count)]


def _cache_snapshot(caches):
    """Copy every value a restored cache holds, in order (arrays as numpy)."""
    values = []

    def walk(value):
        if isinstance(value, mx.array):
            if mx.issubdtype(value.dtype, mx.floating):
                value = value.astype(mx.float32)
            values.append(np.array(value))
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)
        else:
            values.append(value)

    for cache in caches:
        walk(cache.state)
        walk(getattr(cache, "meta_state", None))
    return values


def _same_snapshot(left, right):
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            if not (
                isinstance(a, np.ndarray)
                and isinstance(b, np.ndarray)
                and a.dtype == b.dtype
                and np.array_equal(a, b)
            ):
                return False
        elif a != b:
            return False
    return True


def _decoded_between_restore_steps(load_steps, tokens_before):
    """True if the restore spanned steps and the other row decoded between them."""
    steps = sorted(set(load_steps))
    return len(steps) > 1 and all(
        tokens_before[later] > tokens_before[earlier]
        for earlier, later in zip(steps, steps[1:])
    )


class _RestoreProbe:
    """Record the scheduler step that loads each restored block, and the result."""

    def __init__(self, monkeypatch):
        self.step = 0
        self.loads = []
        self.builds = []
        self.results = []
        self.owners = []  # (step, request id, "load" or "build")
        original = BlockAwarePrefixCache.reconstruct_cache_steps
        probe = self

        def recording(cache, block_table, *args, **kwargs):
            steps = original(cache, block_table, *args, **kwargs)
            while True:
                try:
                    progress = next(steps)
                except StopIteration as done:
                    probe.builds.append(probe.step)
                    probe.owners.append((probe.step, block_table.request_id, "build"))
                    if done.value is not None:
                        probe.results.append(_cache_snapshot(done.value))
                    return done.value
                if progress is None:
                    probe.loads.append(probe.step)
                    probe.owners.append((probe.step, block_table.request_id, "load"))
                yield progress

        monkeypatch.setattr(
            BlockAwarePrefixCache, "reconstruct_cache_steps", recording
        )


def _start_decoding_row(scheduler, request_id, first_token):
    other = Request(
        request_id=request_id,
        prompt=[first_token, 19, 18, 17, 16],
        sampling_params=SamplingParams(max_tokens=48, temperature=0),
    )
    scheduler.add_request(other)
    for _ in range(50):
        scheduler.step()
        if other.num_output_tokens:
            break
    assert other.num_output_tokens and not other.is_finished()
    return other


def _restore_beside_decode(scheduler, probe, prompt, request_id, other_first):
    other = _start_decoding_row(scheduler, f"{request_id}-other", other_first)
    probe.loads.clear()
    probe.builds.clear()
    probe.results.clear()
    cached = Request(
        request_id=request_id,
        prompt=prompt,
        sampling_params=SamplingParams(max_tokens=2, temperature=0),
    )
    scheduler.add_request(cached)
    tokens_before = {}
    for _ in range(100):
        probe.step += 1
        tokens_before[probe.step] = other.num_output_tokens
        scheduler.step()
        if cached.is_finished() and other.is_finished():
            break
    assert cached.is_finished() and other.is_finished()
    assert len(probe.results) == 1
    return SimpleNamespace(
        request=cached,
        loads=list(probe.loads),
        build=probe.builds[0],
        tokens_before=tokens_before,
        result=probe.results[0],
    )


@pytest.mark.parametrize("kind", ["gdn", "rotating"])
def test_restore_loads_a_few_blocks_per_step_while_another_row_decodes(
    mock_tokenizer, tmp_path, monkeypatch, caplog, kind
):
    model, scheduler, prefix = _chunked_scheduler_rig(
        mock_tokenizer, tmp_path, kind, hot_cache_bytes=_HOT
    )
    probe = _RestoreProbe(monkeypatch)
    blocks, per_step = 7, 3
    document = _chunk_test_tokens(4 * blocks + 1)
    try:
        _run_through_scheduler(scheduler, document, len(document) - 1, "store")
        assert scheduler.paged_ssd_cache_manager.wait_for_pending_writes(10)
        monkeypatch.setattr(Scheduler, "_RESTORE_BLOCKS_PER_STEP", per_step)
        with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
            chunked = _restore_beside_decode(
                scheduler, probe, document[: 4 * blocks] + [30, 29], "chunked", 20
            )
        # Control: everything in one step, as before chunking.
        monkeypatch.setattr(Scheduler, "_RESTORE_BLOCKS_PER_STEP", 10**6)
        whole = _restore_beside_decode(
            scheduler, probe, document[: 4 * blocks] + [29, 30], "whole", 21
        )
    finally:
        scheduler.shutdown()

    assert chunked.request.cached_tokens == whole.request.cached_tokens == 4 * blocks
    assert chunked.request.num_output_tokens == 2
    assert len(chunked.loads) == len(whole.loads) == blocks
    load_steps = sorted(set(chunked.loads))
    assert len(load_steps) == math.ceil(blocks / per_step)
    assert all(chunked.loads.count(step) <= per_step for step in load_steps)
    assert _decoded_between_restore_steps(chunked.loads, chunked.tokens_before)
    # The layers are built on a step that loads no block.
    assert chunked.build > max(load_steps)
    assert f"Chunked prefix cache restore for chunked: {blocks} blocks over" in (
        caplog.text
    )
    assert len(set(whole.loads)) == 1
    assert not _decoded_between_restore_steps(whole.loads, whole.tokens_before)
    assert whole.build == whole.loads[0]

    assert _same_snapshot(chunked.result, whole.result)
    # Control: one flipped byte in one tensor must be seen.
    flipped = [value.copy() if isinstance(value, np.ndarray) else value
               for value in chunked.result]
    index = next(
        i for i, v in enumerate(flipped) if isinstance(v, np.ndarray) and v.size
    )
    flipped[index].view(np.uint8).reshape(-1)[0] ^= 1
    assert not _same_snapshot(flipped, whole.result)


def _hold_restore_after_first_step(scheduler, document, blocks):
    other = _start_decoding_row(scheduler, "other", 20)
    cached = Request(
        request_id="cached",
        prompt=document[: 4 * blocks] + [30, 29],
        sampling_params=SamplingParams(max_tokens=2, temperature=0),
    )
    scheduler.add_request(cached)
    scheduler.step()
    restore = scheduler._chunked_restores["cached"]
    assert 0 < restore.blocks < blocks
    return other, cached, restore


def test_aborted_chunked_restore_releases_its_blocks_and_data(
    mock_tokenizer, tmp_path, monkeypatch
):
    model, scheduler, prefix = _chunked_scheduler_rig(
        mock_tokenizer, tmp_path, "gdn", hot_cache_bytes=_HOT
    )
    blocks = 6
    document = _chunk_test_tokens(4 * blocks + 1)
    try:
        _run_through_scheduler(scheduler, document, len(document) - 1, "store")
        assert scheduler.paged_ssd_cache_manager.wait_for_pending_writes(10)
        monkeypatch.setattr(Scheduler, "_RESTORE_BLOCKS_PER_STEP", 2)
        other, cached, restore = _hold_restore_after_first_step(
            scheduler, document, blocks
        )
        paged = scheduler.paged_cache_manager
        block_ids = list(paged.get_block_table("cached").block_ids)
        refs = [paged.allocated_blocks[bid].ref_count for bid in block_ids]

        scheduler.abort_request("cached")
        scheduler.step()

        assert "cached" not in scheduler._chunked_restores
        assert restore.steps.gi_frame is None
        assert "cached" not in scheduler.requests
        assert [paged.allocated_blocks[bid].ref_count for bid in block_ids] == [
            ref - 1 for ref in refs
        ]
        for _ in range(100):
            scheduler.step()
            if other.is_finished():
                break
        assert other.is_finished() and other.num_output_tokens == 48
    finally:
        scheduler.shutdown()


def test_block_lost_between_restore_steps_restores_the_valid_prefix(
    mock_tokenizer, tmp_path, monkeypatch
):
    model, scheduler, prefix = _chunked_scheduler_rig(
        mock_tokenizer, tmp_path, "gdn", hot_cache_bytes=_HOT
    )
    blocks, lost = 6, 4
    document = _chunk_test_tokens(4 * blocks + 1)
    try:
        _run_through_scheduler(scheduler, document, len(document) - 1, "store")
        assert scheduler.paged_ssd_cache_manager.wait_for_pending_writes(10)
        monkeypatch.setattr(Scheduler, "_RESTORE_BLOCKS_PER_STEP", 2)
        other, cached, restore = _hold_restore_after_first_step(
            scheduler, document, blocks
        )
        assert restore.blocks < lost
        paged = scheduler.paged_cache_manager
        block_id = paged.get_block_table("cached").block_ids[lost]
        lost_hash = paged.allocated_blocks[block_id].block_hash
        ssd = scheduler.paged_ssd_cache_manager
        ssd.delete_block(lost_hash)  # hot cache, pending writes and file
        loaded, _meta = ssd.load_block_with_metadata(
            lost_hash, promote_to_hot_cache=False
        )
        assert loaded is None
        for _ in range(100):
            scheduler.step()
            if cached.is_finished():
                break
        assert cached.cached_tokens == 4 * lost
        assert cached.num_output_tokens == 2
    finally:
        scheduler.shutdown()


def test_request_behind_a_chunked_restore_waits_for_its_build(
    mock_tokenizer, tmp_path, monkeypatch
):
    model, scheduler, prefix = _chunked_scheduler_rig(
        mock_tokenizer, tmp_path, "gdn", hot_cache_bytes=_HOT
    )
    probe = _RestoreProbe(monkeypatch)
    blocks = 7
    document = _chunk_test_tokens(4 * blocks + 1)
    try:
        _run_through_scheduler(scheduler, document, len(document) - 1, "store")
        assert scheduler.paged_ssd_cache_manager.wait_for_pending_writes(10)
        monkeypatch.setattr(Scheduler, "_RESTORE_BLOCKS_PER_STEP", 3)
        other = _start_decoding_row(scheduler, "other", 20)
        probe.loads.clear()
        probe.builds.clear()
        cached = Request(
            request_id="cached",
            prompt=document[: 4 * blocks] + [30, 29],
            sampling_params=SamplingParams(max_tokens=2, temperature=0),
        )
        scheduler.add_request(cached)
        for _ in range(2):
            probe.step += 1
            scheduler.step()
        assert scheduler._chunked_restores["cached"].blocks == 6
        # Arrives as the restore loads its last block. Even with decode
        # fairness off (the rig's setting) it is not promoted past the restore.
        short = Request(
            request_id="short",
            prompt=[25, 24, 23, 22, 21],
            sampling_params=SamplingParams(max_tokens=2, temperature=0),
        )
        scheduler.add_request(short)
        probe.step += 1
        scheduler.step()
        last_load_step = probe.step
        assert [r.request_id for r in scheduler.waiting] == ["cached", "short"]
        for _ in range(100):
            probe.step += 1
            scheduler.step()
            if cached.is_finished() and short.is_finished():
                break
        assert short.is_finished() and cached.is_finished()
        assert cached.cached_tokens == 4 * blocks
    finally:
        scheduler.shutdown()
    assert max(probe.loads) == last_load_step
    assert probe.builds == [last_load_step + 1]


def _stored_rig(mock_tokenizer, tmp_path, monkeypatch, blocks, per_step, hot=_HOT):
    model, scheduler, prefix = _chunked_scheduler_rig(
        mock_tokenizer, tmp_path, "gdn", hot_cache_bytes=hot
    )
    probe = _RestoreProbe(monkeypatch)
    document = _chunk_test_tokens(4 * blocks + 1)
    _run_through_scheduler(scheduler, document, len(document) - 1, "store")
    assert scheduler.paged_ssd_cache_manager.wait_for_pending_writes(10)
    monkeypatch.setattr(Scheduler, "_RESTORE_BLOCKS_PER_STEP", per_step)
    probe.loads.clear()
    probe.builds.clear()
    probe.owners.clear()
    return scheduler, probe, document


def _cached_request(document, blocks, request_id, suffix=(30, 29)):
    return Request(
        request_id=request_id,
        prompt=document[: 4 * blocks] + list(suffix),
        sampling_params=SamplingParams(max_tokens=2, temperature=0),
    )


def _step_until(scheduler, probe, done, limit=100):
    for _ in range(limit):
        probe.step += 1
        scheduler.step()
        if done():
            return
    raise AssertionError("requests did not finish")


def test_cached_requests_restore_in_arrival_order_within_the_block_budget(
    mock_tokenizer, tmp_path, monkeypatch
):
    blocks, per_step = 7, 3
    scheduler, probe, document = _stored_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks, per_step
    )
    try:
        _start_decoding_row(scheduler, "other", 20)
        first = _cached_request(document, blocks, "first")
        second = _cached_request(document, blocks, "second", suffix=(29, 30))
        scheduler.add_request(first)
        scheduler.add_request(second)
        admitted = {}

        def done():
            for request in (first, second):
                if request not in scheduler.waiting:
                    admitted.setdefault(request.request_id, probe.step)
            return first.is_finished() and second.is_finished()

        _step_until(scheduler, probe, done)
    finally:
        scheduler.shutdown()

    assert first.cached_tokens == second.cached_tokens == 4 * blocks
    loads = {}
    builds = {}
    for step, owner, kind in probe.owners:
        (loads if kind == "load" else builds).setdefault(owner, []).append(step)
    steps_with_loads = [step for step, _o, kind in probe.owners if kind == "load"]
    assert all(steps_with_loads.count(step) <= per_step for step in steps_with_loads)
    assert not set(steps_with_loads) & set(builds["first"] + builds["second"])
    assert max(loads["first"]) < builds["first"][0] < min(loads["second"])
    assert max(loads["second"]) < builds["second"][0]
    # Admitting a restored request is its step's restore work.
    assert admitted["first"] not in steps_with_loads


def test_cache_error_recovery_closes_a_paused_restore(
    mock_tokenizer, tmp_path, monkeypatch, caplog
):
    blocks = 6
    scheduler, probe, document = _stored_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks, 2
    )
    try:
        other, cached, restore = _hold_restore_after_first_step(
            scheduler, document, blocks
        )
        # What step() runs on a cache-corruption error.
        scheduler._recover_from_cache_error()
        scheduler._reschedule_running_requests(is_corruption=True)
        assert "cached" not in scheduler._chunked_restores
        assert restore.steps.gi_frame is None
        with caplog.at_level(logging.WARNING):
            _step_until(
                scheduler, probe, lambda: cached.is_finished() and other.is_finished()
            )
    finally:
        scheduler.shutdown()
    assert "unknown block" not in caplog.text
    # A fresh lookup after the clear: the whole prefix again, or a clean miss.
    assert cached.cached_tokens in (0, 4 * blocks)


def test_paused_restore_is_not_held_by_a_newer_in_flight_store(
    mock_tokenizer, tmp_path, monkeypatch
):
    blocks = 6
    scheduler, probe, document = _stored_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks, 2
    )
    store = concurrent.futures.Future()
    try:
        other, cached, restore = _hold_restore_after_first_step(
            scheduler, document, blocks
        )
        scheduler._inflight_store_futures["store"] = store
        scheduler._inflight_store_info["store"] = _InflightStoreInfo(
            tokens=list(cached.prompt_token_ids)
        )
        assert scheduler._find_relevant_inflight_store(cached) is not None
        scheduler.step()
        assert restore.blocks == 4
        assert "cached" not in scheduler._cache_freshness_waits
    finally:
        store.set_result(None)
        scheduler._inflight_store_futures.pop("store", None)
        scheduler._inflight_store_info.pop("store", None)
        scheduler.shutdown()


@pytest.mark.parametrize("hot", [_HOT, 0])
def test_restore_runs_in_one_step_unless_slicing_spreads_the_reads(
    mock_tokenizer, tmp_path, monkeypatch, hot
):
    # With the hot cache on, nothing else running leaves no one to stall.
    # With it off, block loads read no data, so slicing would spread nothing.
    blocks = 6
    scheduler, probe, document = _stored_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks, 2, hot=hot
    )
    try:
        other = None if hot else _start_decoding_row(scheduler, "other", 20)
        probe.loads.clear()
        cached = _cached_request(document, blocks, "cached")
        scheduler.add_request(cached)
        _step_until(
            scheduler,
            probe,
            lambda: cached.is_finished() and (other is None or other.is_finished()),
        )
    finally:
        scheduler.shutdown()
    assert cached.cached_tokens == 4 * blocks
    assert len(probe.loads) == blocks
    assert set(probe.loads) == set(probe.builds) == {probe.loads[0]}


def test_restore_slices_owe_the_decoding_rows_time(
    mock_tokenizer, tmp_path, monkeypatch
):
    blocks = 6
    scheduler, probe, document = _stored_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks, 2
    )
    accrued = []
    accrue = Scheduler._accrue_decode_debt

    def recording(self, chunk_seconds):
        accrued.append((probe.step, chunk_seconds))
        return accrue(self, chunk_seconds)

    try:
        other = _start_decoding_row(scheduler, "other", 20)
        monkeypatch.setattr(Scheduler, "_accrue_decode_debt", recording)
        cached = _cached_request(document, blocks, "cached")
        scheduler.add_request(cached)
        _step_until(
            scheduler, probe, lambda: cached.is_finished() and other.is_finished()
        )
    finally:
        scheduler.shutdown()
    load_steps = sorted(set(probe.loads))
    assert len(load_steps) == 3
    restore_debts = [(step, s) for step, s in accrued if step in load_steps]
    assert sorted(step for step, _s in restore_debts) == load_steps
    assert all(seconds > 0 for _step, seconds in restore_debts)


def test_no_request_is_admitted_in_a_step_where_the_restore_loaded_blocks(
    mock_tokenizer, tmp_path, monkeypatch
):
    blocks = 6
    scheduler, probe, document = _stored_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks, 2
    )
    try:
        other = _start_decoding_row(scheduler, "other", 20)
        scheduler._decode_fairness = True  # the server default
        probe.loads.clear()
        cached = _cached_request(document, blocks, "cached")
        short = Request(
            request_id="short",
            prompt=[25, 24, 23, 22, 21],
            sampling_params=SamplingParams(max_tokens=2, temperature=0),
        )
        scheduler.add_request(cached)
        scheduler.add_request(short)
        admitted_at = None
        for _ in range(300):
            probe.step += 1
            scheduler.step()
            if admitted_at is None and short not in scheduler.waiting:
                admitted_at = probe.step
            if cached.is_finished() and short.is_finished() and other.is_finished():
                break
        assert cached.is_finished() and short.is_finished()
    finally:
        scheduler.shutdown()
    assert cached.cached_tokens == 4 * blocks
    assert len(set(probe.loads)) == 3
    # A slice is that step's prefill work, as a prompt chunk is.
    assert admitted_at not in set(probe.loads)


def test_paused_restore_put_behind_another_request_gives_its_blocks_back(
    mock_tokenizer, tmp_path, monkeypatch
):
    blocks = 6
    scheduler, probe, document = _stored_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks, 2
    )
    try:
        other, cached, restore = _hold_restore_after_first_step(
            scheduler, document, blocks
        )
        paged = scheduler.paged_cache_manager
        block_ids = list(paged.get_block_table("cached").block_ids)
        refs = [paged.allocated_blocks[bid].ref_count for bid in block_ids]
        blocker = Request(
            request_id="blocker",
            prompt=[24, 23, 22, 21, 20],
            sampling_params=SamplingParams(max_tokens=2, temperature=0),
        )
        scheduler.add_request(blocker)
        # In front of the paused restore, as a requeue's appendleft puts it,
        # while the memory enforcer holds admission.
        scheduler.waiting.remove(blocker)
        scheduler.waiting.appendleft(blocker)
        scheduler._admission_paused = True
        scheduler.step()
        assert "cached" not in scheduler._chunked_restores
        assert restore.steps.gi_frame is None
        assert paged.get_block_table("cached") is None
        # One reference per block returned; the blocks stay cached.
        assert [paged.allocated_blocks[bid].ref_count for bid in block_ids] == [
            ref - 1 for ref in refs
        ]
        assert [r.request_id for r in scheduler.waiting] == ["blocker", "cached"]
        scheduler._admission_paused = False
        _step_until(
            scheduler,
            probe,
            lambda: cached.is_finished() and blocker.is_finished(),
        )
    finally:
        scheduler.shutdown()
    # It started over at the head and restored the whole prefix.
    assert cached.cached_tokens == 4 * blocks


def test_rows_requeued_for_recovery_stay_ahead_of_a_paused_restore(
    mock_tokenizer, tmp_path, monkeypatch
):
    blocks = 6
    scheduler, probe, document = _stored_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks, 2
    )
    try:
        other, cached, restore = _hold_restore_after_first_step(
            scheduler, document, blocks
        )
        requeued = Request(
            request_id="requeued",
            prompt=[24, 23, 22, 21, 20],
            sampling_params=SamplingParams(max_tokens=2, temperature=0),
        )
        scheduler.add_request(requeued)
        # What memory requeue does: back at the front, admitted first.
        scheduler.waiting.remove(requeued)
        scheduler.waiting.appendleft(requeued)
        scheduler._memory_requeue_ids.add("requeued")
        scheduler.step()
        # Put behind the requeued row, the paused restore returned its blocks.
        assert restore.steps.gi_frame is None
        assert scheduler.paged_cache_manager.get_block_table("cached") is None
        admitted = []
        for _ in range(200):
            probe.step += 1
            scheduler.step()
            for request in (requeued, cached):
                waiting = request in scheduler.waiting
                if request.request_id not in admitted and not waiting:
                    admitted.append(request.request_id)
            if requeued.is_finished() and cached.is_finished() and other.is_finished():
                break
        assert requeued.is_finished() and cached.is_finished()
    finally:
        scheduler.shutdown()
    assert admitted == ["requeued", "cached"]
    assert cached.cached_tokens == 4 * blocks


def _prefix_snapshot(caches):
    """_cache_snapshot over the tokens a cache holds, not its spare capacity.

    A plain KV cache's state is its whole buffer and its offset.
    """
    trimmed = []
    for cache in caches:
        if type(cache) in scheduler_module._STEP_GROWN_KV_CACHE_TYPES:
            offset = cache.offset
            cache = SimpleNamespace(
                state=(
                    cache.keys[..., :offset, :],
                    cache.values[..., :offset, :],
                    offset,
                )
            )
        trimmed.append(cache)
    return _cache_snapshot(trimmed)


class _RestorePieces:
    """Record the step of each layer build and cache grow, and the restored cache.

    The snapshot is taken when the request's cache fields are set.
    """

    def __init__(self, monkeypatch, probe):
        self.builds = []
        self.grows = []  # (step, capacity)
        self.snapshots = {}
        settle = BlockAwarePrefixCache._settle_restored_layer
        grow = scheduler_module._grow_kv_capacity
        prepare = Scheduler._prepare_prefix_cache_for_request
        pieces = self

        def settling(cache, *args, **kwargs):
            pieces.builds.append(probe.step)
            return settle(cache, *args, **kwargs)

        def growing(cache, capacity):
            pieces.grows.append((probe.step, capacity))
            return grow(cache, capacity)

        def preparing(scheduler, request, *args, **kwargs):
            result = prepare(scheduler, request, *args, **kwargs)
            rid = request.request_id
            if request.prompt_cache is not None and rid not in pieces.snapshots:
                pieces.snapshots[rid] = _prefix_snapshot(request.prompt_cache)
            return result

        monkeypatch.setattr(BlockAwarePrefixCache, "_settle_restored_layer", settling)
        monkeypatch.setattr(scheduler_module, "_grow_kv_capacity", growing)
        monkeypatch.setattr(Scheduler, "_prepare_prefix_cache_for_request", preparing)


def _pieces_rig(mock_tokenizer, tmp_path, monkeypatch, blocks):
    scheduler, probe, document = _stored_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks, 10**6
    )
    # Build layer by layer, as a restore of 64K tokens or more does.
    monkeypatch.setattr(prefix_cache_module, "_RESTORE_BOUND_MIN_TOKENS", 1)
    return scheduler, probe, document, _RestorePieces(monkeypatch, probe)


def _restore_in_pieces(scheduler, probe, pieces, cached, other):
    """Step until *cached* (and *other*) finish; return when each piece ran."""
    pieces.builds.clear()
    pieces.grows.clear()
    probe.loads.clear()
    scheduler.add_request(cached)
    admitted = None
    tokens_before = {}
    for _ in range(300):
        probe.step += 1
        tokens_before[probe.step] = other.num_output_tokens if other else 0
        scheduler.step()
        if admitted is None and cached not in scheduler.waiting:
            admitted = probe.step
        if cached.is_finished() and (other is None or other.is_finished()):
            break
    assert cached.is_finished() and (other is None or other.is_finished())
    return SimpleNamespace(
        loads=list(probe.loads),
        builds=list(pieces.builds),
        grows=list(pieces.grows),
        admitted=admitted,
        tokens_before=tokens_before,
    )


def test_restore_builds_a_layer_per_step_while_another_row_decodes(
    mock_tokenizer, tmp_path, monkeypatch
):
    blocks = 7
    scheduler, probe, document, pieces = _pieces_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks
    )
    try:
        # Control: nothing else running, so the restore runs in one go.
        lone = _cached_request(document, blocks, "lone", suffix=(30, 29))
        whole = _restore_in_pieces(scheduler, probe, pieces, lone, None)
        other = _start_decoding_row(scheduler, "other", 20)
        # Every block and layer is its own step's share.
        monkeypatch.setattr(Scheduler, "_RESTORE_STEP_SECONDS", 0.0)
        cached = _cached_request(document, blocks, "cached", suffix=(29, 30))
        spread = _restore_in_pieces(scheduler, probe, pieces, cached, other)
    finally:
        scheduler.shutdown()

    assert lone.cached_tokens == cached.cached_tokens == 4 * blocks
    assert cached.num_output_tokens == 2
    # The control's pieces all ran in its admission step.
    assert len(whole.builds) == 2
    assert set(whole.loads + whole.builds) == {whole.admitted}

    # One piece per step, in order, the other row decoding between them.
    assert len(spread.loads) == blocks and len(spread.builds) == 2
    work = spread.loads + spread.builds
    assert len(set(work)) == len(work) == blocks + 2
    assert max(spread.loads) < min(spread.builds)
    assert max(spread.builds) < spread.admitted
    assert _decoded_between_restore_steps(work, spread.tokens_before)
    assert spread.admitted not in work
    # The first prefill chunk still grows the KV cache, after admission.
    assert [step for step, _c in whole.grows] == [whole.admitted]
    assert [step for step, _c in spread.grows] == [spread.admitted]
    assert [c for _s, c in spread.grows] == [c for _s, c in whole.grows]

    assert _same_snapshot(pieces.snapshots["cached"], pieces.snapshots["lone"])
    flipped = [
        value.copy() if isinstance(value, np.ndarray) else value
        for value in pieces.snapshots["cached"]
    ]
    index = next(
        i for i, v in enumerate(flipped) if isinstance(v, np.ndarray) and v.size
    )
    flipped[index].view(np.uint8).reshape(-1)[0] ^= 1
    assert not _same_snapshot(flipped, pieces.snapshots["lone"])


@pytest.mark.parametrize("phase", ["build", "ready"])
@pytest.mark.parametrize("how", ["abort", "requeue"])
def test_restore_paused_while_building_or_ready_leaves_the_request_as_it_was(
    mock_tokenizer, tmp_path, monkeypatch, phase, how
):
    blocks = 6
    scheduler, probe, document, pieces = _pieces_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks
    )
    if phase == "build":
        # Paused after its first layer.
        monkeypatch.setattr(Scheduler, "_RESTORE_STEP_SECONDS", 0.0)
    else:
        # Paused at its ready point: its build ran on a step that loaded no
        # block, so admission waits for the next step.
        monkeypatch.setattr(Scheduler, "_RESTORE_BLOCKS_PER_STEP", 2)
        monkeypatch.setattr(Scheduler, "_RESTORE_STEP_SECONDS", 10**6)
    try:
        other = _start_decoding_row(scheduler, "other", 20)
        pieces.builds.clear()
        cached = _cached_request(document, blocks, "cached")
        scheduler.add_request(cached)
        paged = scheduler.paged_cache_manager

        def reached():
            if phase == "build":
                return bool(pieces.builds)
            restore = scheduler._chunked_restores.get("cached")
            return restore is not None and restore.ready

        for _ in range(50):
            probe.step += 1
            scheduler.step()
            if reached():
                break
        restore = scheduler._chunked_restores["cached"]
        assert restore.ready == (phase == "ready")
        assert len(pieces.builds) == (1 if phase == "build" else 2)
        assert cached.prompt_cache is None and cached.block_table is None
        assert cached.cached_tokens == 0
        block_ids = list(paged.get_block_table("cached").block_ids)
        assert len(block_ids) == blocks
        refs = [paged.allocated_blocks[bid].ref_count for bid in block_ids]

        if how == "abort":
            scheduler.abort_request("cached")
            scheduler.step()
            assert "cached" not in scheduler.requests
        else:
            blocker = Request(
                request_id="blocker",
                prompt=[24, 23, 22, 21, 20],
                sampling_params=SamplingParams(max_tokens=2, temperature=0),
            )
            scheduler.add_request(blocker)
            scheduler.waiting.remove(blocker)
            scheduler.waiting.appendleft(blocker)
            scheduler._admission_paused = True
            scheduler.step()
            assert [r.request_id for r in scheduler.waiting] == ["blocker", "cached"]
            assert cached.prompt_cache is None and cached.cached_tokens == 0

        assert "cached" not in scheduler._chunked_restores
        assert restore.steps.gi_frame is None
        # One reference per block returned; the blocks stay cached.
        assert [paged.allocated_blocks[bid].ref_count for bid in block_ids] == [
            ref - 1 for ref in refs
        ]
        if how == "requeue":
            assert paged.get_block_table("cached") is None
            scheduler._admission_paused = False
            _step_until(
                scheduler,
                probe,
                lambda: cached.is_finished() and blocker.is_finished(),
            )
            assert cached.cached_tokens == 4 * blocks
        _step_until(scheduler, probe, other.is_finished)
        assert other.num_output_tokens == 48
    finally:
        scheduler.shutdown()


def test_deepseek_restore_runs_in_one_go_with_its_replay_arguments(
    mock_tokenizer, tmp_path, monkeypatch
):
    blocks = 6
    scheduler, probe, document, pieces = _pieces_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks
    )
    monkeypatch.setattr(Scheduler, "_RESTORE_BLOCKS_PER_STEP", 2)
    monkeypatch.setattr(Scheduler, "_RESTORE_STEP_SECONDS", 10**6)
    calls = []
    reconstruct = BlockAwarePrefixCache.reconstruct_cache

    def recording(self, block_table, promote_to_hot_cache=True, **kwargs):
        calls.append(sorted(kwargs))
        return reconstruct(self, block_table, promote_to_hot_cache, **kwargs)

    monkeypatch.setattr(BlockAwarePrefixCache, "reconstruct_cache", recording)
    try:
        other = _start_decoding_row(scheduler, "other", 20)
        # Its replay guard can pause or reject the request, which only
        # admission handles.
        scheduler.model.model_type = "deepseek_v41"
        cached = _cached_request(document, blocks, "cached")
        spread = _restore_in_pieces(scheduler, probe, pieces, cached, other)
    finally:
        scheduler.shutdown()
    assert cached.cached_tokens == 4 * blocks
    assert len(set(spread.loads)) == 1
    assert calls == [["prompt_tokens", "replay_guard"]]


def test_restore_under_way_skips_the_live_prefix_wait_and_publish(
    mock_tokenizer, tmp_path, monkeypatch
):
    blocks = 6
    scheduler, probe, document, pieces = _pieces_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks
    )
    monkeypatch.setattr(Scheduler, "_RESTORE_BLOCKS_PER_STEP", 2)
    monkeypatch.setattr(Scheduler, "_RESTORE_STEP_SECONDS", 10**6)
    # A live prefill that could share a longer prefix with the waiting head
    # while its restore is under way; the restore has done its lookup.
    monkeypatch.setattr(
        Scheduler,
        "_should_defer_for_live_prefix",
        lambda self, request: request.request_id in self._chunked_restores,
    )
    published = []
    monkeypatch.setattr(
        Scheduler,
        "_publish_live_prefix",
        lambda self, waiter: published.append(waiter.request_id),
    )
    try:
        other = _start_decoding_row(scheduler, "other", 20)
        cached = _cached_request(document, blocks, "cached")
        spread = _restore_in_pieces(scheduler, probe, pieces, cached, other)
    finally:
        scheduler.shutdown()
    assert cached.cached_tokens == 4 * blocks
    assert len(set(spread.loads)) == 3
    # Once, before the lookup, as for any admission.
    assert published.count("cached") == 1


def test_restored_request_is_admitted_on_a_step_after_its_last_piece(
    mock_tokenizer, tmp_path, monkeypatch
):
    blocks = 6
    scheduler, probe, document, pieces = _pieces_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks
    )
    monkeypatch.setattr(Scheduler, "_RESTORE_BLOCKS_PER_STEP", 2)
    # Only the block budget splits the work here, so the steps do not depend
    # on how fast this machine runs.
    monkeypatch.setattr(Scheduler, "_RESTORE_STEP_SECONDS", 10**6)
    try:
        other = _start_decoding_row(scheduler, "other", 20)
        cached = _cached_request(document, blocks, "cached")
        spread = _restore_in_pieces(scheduler, probe, pieces, cached, other)
    finally:
        scheduler.shutdown()
    assert cached.cached_tokens == 4 * blocks
    load_steps = sorted(set(spread.loads))
    assert len(load_steps) == 3
    # The layers are built together on the next step ...
    assert len(spread.builds) == 2
    assert set(spread.builds) == {max(load_steps) + 1}
    # ... and the request is admitted on the step after that.
    assert spread.admitted == max(spread.builds) + 1


def _wrap_restore_steps(monkeypatch, on_progress=None, result=lambda value: value):
    """Wrap reconstruct_cache_steps: call on_progress(progress, block_table) per
    yield, and map the result."""
    steps = BlockAwarePrefixCache.reconstruct_cache_steps

    def wrapped(cache, block_table, *args, **kwargs):
        inner = steps(cache, block_table, *args, **kwargs)
        while True:
            try:
                progress = next(inner)
            except StopIteration as done:
                return result(done.value)
            if on_progress is not None:
                on_progress(progress, block_table)
            yield progress

    monkeypatch.setattr(BlockAwarePrefixCache, "reconstruct_cache_steps", wrapped)


def test_restore_time_limit_counts_the_whole_step(
    mock_tokenizer, tmp_path, monkeypatch
):
    # A two-block restore finishes in its first share and leaves the step's
    # block budget, so a longer restore behind it starts in the same step,
    # but only with the time left. Blocks are slow, so the 0.2 s margins
    # dwarf this machine's own overhead.
    load_seconds, limit = 0.25, 0.7
    blocks = 6
    scheduler, probe, document = _stored_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks, 10**6
    )
    monkeypatch.setattr(Scheduler, "_RESTORE_STEP_SECONDS", limit)
    _wrap_restore_steps(
        monkeypatch,
        on_progress=lambda progress, _table: (
            progress is None and time.sleep(load_seconds)
        ),
    )
    try:
        other = _start_decoding_row(scheduler, "other", 20)
        probe.owners.clear()
        first = _cached_request(document, 2, "first")
        second = _cached_request(document, blocks, "second", suffix=(29, 30))
        scheduler.add_request(first)
        scheduler.add_request(second)
        _step_until(
            scheduler,
            probe,
            lambda: first.is_finished()
            and second.is_finished()
            and other.is_finished(),
        )
    finally:
        scheduler.shutdown()
    assert first.cached_tokens == 2 * 4
    assert second.cached_tokens == 4 * blocks
    loads = {}
    for step, owner, kind in probe.owners:
        if kind == "load":
            loads.setdefault(owner, []).append(step)
    shared = loads["first"][0]
    assert loads["first"] == [shared, shared] == [min(loads["second"])] * 2
    # 0.5 s of the step's 0.7 s went to the first restore: one block left.
    assert loads["second"].count(shared) == 1
    # The next step starts with the whole limit again.
    assert loads["second"].count(shared + 1) >= 2


def test_restore_that_fails_after_spanning_steps_is_admitted_on_a_later_step(
    mock_tokenizer, tmp_path, monkeypatch
):
    blocks = 6
    scheduler, probe, document, pieces = _pieces_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks
    )
    monkeypatch.setattr(Scheduler, "_RESTORE_BLOCKS_PER_STEP", 2)
    monkeypatch.setattr(Scheduler, "_RESTORE_STEP_SECONDS", 10**6)
    # Every block loads and every layer builds, then the restore reports
    # failure, as a cache whose layers do not check out does.
    _wrap_restore_steps(monkeypatch, result=lambda value: None)
    try:
        other = _start_decoding_row(scheduler, "other", 20)
        cached = _cached_request(document, blocks, "cached")
        spread = _restore_in_pieces(scheduler, probe, pieces, cached, other)
    finally:
        scheduler.shutdown()
    # Admitted as a cache miss, on the step after the failed build.
    assert cached.cached_tokens == 0 and cached.num_output_tokens == 2
    load_steps = sorted(set(spread.loads))
    assert len(load_steps) == 3
    assert set(spread.builds) == {max(load_steps) + 1}
    assert spread.admitted == max(spread.builds) + 1


def _load_steps(probe):
    loads = {}
    for step, owner, kind in probe.owners:
        if kind == "load":
            loads.setdefault(owner, []).append(step)
    return loads


def test_restore_does_not_start_once_the_step_time_is_spent(
    mock_tokenizer, tmp_path, monkeypatch
):
    # The first restore spends the step's time in work no block or layer
    # check sees (here its block bookkeeping), then is admitted. The restore
    # behind it must not load a block in that step.
    limit = 0.3
    blocks = 6
    scheduler, probe, document = _stored_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks, 10**6
    )
    monkeypatch.setattr(Scheduler, "_RESTORE_STEP_SECONDS", limit)
    _wrap_restore_steps(
        monkeypatch,
        on_progress=lambda progress, table: (
            progress is RESTORE_BLOCKS_LOADED
            and table.request_id == "first"
            and time.sleep(limit + 0.1)
        ),
    )
    try:
        other = _start_decoding_row(scheduler, "other", 20)
        probe.owners.clear()
        first = _cached_request(document, 1, "first")
        second = _cached_request(document, blocks, "second", suffix=(29, 30))
        scheduler.add_request(first)
        scheduler.add_request(second)
        _step_until(
            scheduler,
            probe,
            lambda: first.is_finished()
            and second.is_finished()
            and other.is_finished(),
        )
    finally:
        scheduler.shutdown()
    assert first.cached_tokens == 4 and second.cached_tokens == 4 * blocks
    loads = _load_steps(probe)
    assert len(loads["first"]) == 1
    assert min(loads["second"]) > loads["first"][0]


def test_dropping_a_finished_failed_restore_leaves_its_cache_miss_as_it_is(
    mock_tokenizer, tmp_path, monkeypatch, caplog
):
    blocks = 6
    scheduler, probe, document, pieces = _pieces_rig(
        mock_tokenizer, tmp_path, monkeypatch, blocks
    )
    monkeypatch.setattr(Scheduler, "_RESTORE_BLOCKS_PER_STEP", 2)
    monkeypatch.setattr(Scheduler, "_RESTORE_STEP_SECONDS", 10**6)
    _wrap_restore_steps(monkeypatch, result=lambda value: None)
    lookups = []
    fetch = BlockAwarePrefixCache.fetch_cache

    def counting(cache, request_id, *args, **kwargs):
        lookups.append(request_id)
        return fetch(cache, request_id, *args, **kwargs)

    monkeypatch.setattr(BlockAwarePrefixCache, "fetch_cache", counting)
    try:
        other = _start_decoding_row(scheduler, "other", 20)
        cached = _cached_request(document, blocks, "cached")
        scheduler.add_request(cached)
        for _ in range(50):
            probe.step += 1
            scheduler.step()
            restore = scheduler._chunked_restores.get("cached")
            if restore is not None and restore.ready:
                break
        # Failed and finished, waiting a step for admission as a cache miss.
        assert restore.steps.gi_frame is None
        blocker = Request(
            request_id="blocker",
            prompt=[24, 23, 22, 21, 20],
            sampling_params=SamplingParams(max_tokens=2, temperature=0),
        )
        scheduler.add_request(blocker)
        scheduler.waiting.remove(blocker)
        scheduler.waiting.appendleft(blocker)
        scheduler._admission_paused = True
        with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
            scheduler.step()
        assert "cached" not in scheduler._chunked_restores
        assert "Prefix cache restore for cached dropped" not in caplog.text
        scheduler._admission_paused = False
        _step_until(
            scheduler,
            probe,
            lambda: cached.is_finished() and blocker.is_finished(),
        )
    finally:
        scheduler.shutdown()
    # Admitted as the cache miss it already was, without a second lookup.
    assert cached.cached_tokens == 0 and cached.num_output_tokens == 2
    assert lookups.count("cached") == 1
