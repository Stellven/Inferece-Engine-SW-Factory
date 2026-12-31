"""Thin adapter firewall bridging ``spark_rsi`` to existing M2 modules and OS/GPU probes.

Per M3_RSI_PLAN.md Sec 1.1, ONLY modules inside this ``adapters/`` subpackage may import
existing M2 ``jiuwenswarm.factory.*`` modules.
"""
from .api_routes import handle_get_blackboard, handle_post_broadcast
from .hw_gate import (
     ClearOutStatus,
    HardwareIsolationGate,
    check_phase_a_build_headroom,
    hard_stop_and_reclaim,
    read_active_gpu_compute_procs,
    read_mem_available_gib,
)
from .llm_client import SerialPhaseALlmClient
from .m2_store import (
    apply_plan_patch_via_m2,
    load_spark_capsule_specs,
    persist_tactic_entries,
    read_historical_diffs,
)

__all__ = [
    'ClearOutStatus',
    'HardwareIsolationGate',
    'SerialPhaseALlmClient',
    'apply_plan_patch_via_m2',
    'check_phase_a_build_headroom',
    'handle_get_blackboard',
    'handle_post_broadcast',
    'hard_stop_and_reclaim',
    'load_spark_capsule_specs',
    'persist_tactic_entries',
    'read_active_gpu_compute_procs',
    'read_historical_diffs',
    'read_mem_available_gib',
]
