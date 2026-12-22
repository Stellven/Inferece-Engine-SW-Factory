"""Unit tests for progressive matrix-ramp schedules across continuous runs."""
from __future__ import annotations

from typing import Any

import pytest

from jiuwenswarm.factory.cockpit_adapters import ContinuousRunController


def test_dimension_and_deliveries_schedule_ramps_and_carries_best_winner() -> None:
    seen: list[dict[str, Any]] = []

    def runner(camp: dict[str, Any], idx: int, spec: dict[str, Any]) -> dict[str, Any]:
        seen.append({
            'iteration': idx,
            'dimension_shape': spec['dimension_shape'],
            'deliveries_per_run': spec['deliveries_per_run'],
            'parent_winner': spec['parent_winner'],
            'resolved_parent_winner': spec['resolved_parent_winner'],
        })
        return {
            'status': 'completed',
            'wave_id': f"gui-wave-{camp['campaign_id']}-iter{idx}",
            'best_candidate_id': f'winner-iter-{idx}',
            'best_decode_tok_s': 100.0 + idx * 10.0,
        }

    ctrl = ContinuousRunController(iteration_runner=runner)
    started = ctrl.start_campaign({
        'prompt': 'Progressive matrix ramp optimization',
        'target_profile': 'bluezone-sm89',
        'iterations_k': 5,
        'deliveries_per_run': 8,
        'dimension_shape': '2x1x2',
        'dimension_schedule': ['2x1x2', '4x1x2', '4x2x2', '4x2x4'],
        'deliveries_schedule': [4, 8, 16, 32],
        'carry_over_best': True,
        'initial_parent_winner': 'baseline-0',
    })

    assert started['dimension_schedule'] == ['2x1x2', '4x1x2', '4x2x2', '4x2x4']
    assert started['deliveries_schedule'] == [4, 8, 16, 32]
    # 4 + 8 + 16 + 32 + 32 (clamped to last entry on iter 5) = 92
    assert started['total_deliveries_budget'] == 92

    done = ctrl.wait_for_campaign(started['campaign_id'], timeout=5.0)
    assert done is not None
    assert done['status'] == 'completed'
    assert done['completed_iterations'] == 5

    expected_dims = ['2x1x2', '4x1x2', '4x2x2', '4x2x4', '4x2x4']
    expected_delivs = [4, 8, 16, 32, 32]
    expected_parents = ['baseline-0', 'winner-iter-1', 'winner-iter-2', 'winner-iter-3', 'winner-iter-4']

    assert [s['dimension_shape'] for s in seen] == expected_dims
    assert [s['deliveries_per_run'] for s in seen] == expected_delivs
    assert [s['resolved_parent_winner'] for s in seen] == expected_parents

    assert [it['dimension_shape'] for it in done['iterations']] == expected_dims
    assert [it['deliveries_per_run'] for it in done['iterations']] == expected_delivs
    assert [it['deliveries_budget'] for it in done['iterations']] == expected_delivs
    assert done['best_tok_s'] == 150.0


def test_schedule_omitted_keeps_static_shape_and_deliveries() -> None:
    seen: list[tuple[Any, int]] = []

    def runner(_camp: dict[str, Any], _idx: int, spec: dict[str, Any]) -> dict[str, Any]:
        seen.append((spec['dimension_shape'], spec['deliveries_per_run']))
        return {'status': 'completed'}

    ctrl = ContinuousRunController(iteration_runner=runner)
    started = ctrl.start_campaign({
        'prompt': 'Static campaign backwards compat',
        'target_profile': 'bluezone-sm89',
        'iterations_k': 3,
        'deliveries_per_run': 8,
        'dimension_shape': '4x1x2',
    })
    assert 'dimension_schedule' not in started
    assert 'deliveries_schedule' not in started
    assert started['total_deliveries_budget'] == 24

    done = ctrl.wait_for_campaign(started['campaign_id'], timeout=5.0)
    assert done is not None and done['status'] == 'completed'
    assert seen == [('4x1x2', 8), ('4x1x2', 8), ('4x1x2', 8)]
    assert [it['dimension_shape'] for it in done['iterations']] == ['4x1x2', '4x1x2', '4x1x2']
    assert [it['deliveries_per_run'] for it in done['iterations']] == [8, 8, 8]


def test_deliveries_schedule_clamps_and_validates_inputs() -> None:
    ctrl = ContinuousRunController(iteration_runner=lambda _c, _i, _s: {'status': 'completed'})
    started = ctrl.start_campaign({
        'prompt': 'Clamp deliveries schedule',
        'iterations_k': 2,
        'deliveries_schedule': [0, 500],
    })
    assert started['deliveries_schedule'] == [1, 128]
    assert started['total_deliveries_budget'] == 129
    ctrl.wait_for_campaign(started['campaign_id'], timeout=5.0)

    with pytest.raises(ValueError, match='dimension_schedule'):
        ctrl.start_campaign({'prompt': 'bad', 'dimension_schedule': []})
    with pytest.raises(ValueError, match='dimension_schedule'):
        ctrl.start_campaign({'prompt': 'bad', 'dimension_schedule': ['   ']})
    with pytest.raises(ValueError, match='deliveries_schedule'):
        ctrl.start_campaign({'prompt': 'bad', 'deliveries_schedule': []})
    with pytest.raises(ValueError, match='deliveries_schedule'):
        ctrl.start_campaign({'prompt': 'bad', 'deliveries_schedule': [True]})
    with pytest.raises(ValueError, match='deliveries_schedule'):
        ctrl.start_campaign({'prompt': 'bad', 'deliveries_schedule': [4.5]})
