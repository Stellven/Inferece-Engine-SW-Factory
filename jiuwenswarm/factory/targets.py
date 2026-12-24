"""Explicit hardware identities shared by requests, labels and admission."""
from dataclasses import dataclass
import os

BLUEZONE = 'bluezone-sm89'
SPARK = 'spark-gb10'

PROFILES = {
    'x86-64-cpu': {'architecture': 'amd64'},
    BLUEZONE: {'architecture': 'amd64', 'cuda': '12.8', 'sm': '89'},
    'jetson-orin': {'architecture': 'arm64', 'cuda': '12.6', 'sm': '87'},
    SPARK: {'architecture': 'arm64', 'cuda': '13', 'sm': '121'},
}

def uses_native_x86(profile, engine=None):
    platform = (engine or {}).get('platform') or {}
    return (profile in {'x86-64-cpu', 'bluezone-sm89'} or os.environ.get('FACTORY_LAB_EXECUTION_MODE') == 'native_x86_64'
            or (platform.get('os') == 'linux' and platform.get('architecture') == 'amd64'
                and bool(os.environ.get('FACTORY_LAB_NATIVE_BINARY'))))

def profile(target):
    name = target.get('profile') if isinstance(target, dict) else target
    if name not in PROFILES:
        raise ValueError('Unsupported target profile: ' + str(name))
    if isinstance(target, dict):
        for key, value in PROFILES[name].items():
            if key in target and target[key] != value:
                raise ValueError('Target ' + key + ' mismatch')
    return name

def labels(name):
    return {'campaign.target.profile': name, **{
        'factory.target.' + key: value for key, value in PROFILES[profile(name)].items()}}

def validate_image(target, row, build_target=None):
    name = profile(target)
    image_labels = row.get('Config', {}).get('Labels') or {}
    if row.get('Architecture') != PROFILES[name]['architecture'] or image_labels.get('campaign.target.profile') != name:
        raise ValueError('Image architecture or target profile mismatch')
    if build_target is not None and profile(build_target) != name:
        raise ValueError('Build target differs from task')
    # Historical Jetson receipts carry only campaign.target.profile.
    if name == 'spark-gb10' and any(image_labels.get(k) != v for k, v in labels(name).items()):
        raise ValueError('Spark image requires CUDA 13 and SM121 labels')
    return name


def admission_image_matches(admission, row):
    try:
        validate_image(admission.get('target_profile', 'jetson-orin'), row)
        return True
    except ValueError:
        return False


HARDWARE_SPECS = {
    'x86-64-cpu': {
        'peak_bw_gbs': 75.0,
        'usable_vram_gib': 64.0,
        'gpu_count': 0,
        'kv_reserve_gib': 4.0,
        'unified_memory': True,
        'prefill_tok_s': 45.0,
        'cpu_moe_bw_gbs': 38.0,
        'gpu_bw_efficiency': 0.50,
        'launch_overhead_ms': 3.5,
        'cuda_graph_launch_ms': 3.5,
    },
    BLUEZONE: {
        'peak_bw_gbs': 736.0,
        'usable_vram_gib': 16.0,
        'gpu_count': 2,
        'kv_reserve_gib': 1.5,
        'unified_memory': False,
        'prefill_tok_s': 1800.0,
        'cpu_moe_bw_gbs': 45.0,
        'gpu_bw_efficiency': 0.62,
        'launch_overhead_ms': 1.6,
        'cuda_graph_launch_ms': 0.22,
    },
    'jetson-orin': {
        'peak_bw_gbs': 204.8,
        'usable_vram_gib': 56.0,
        'gpu_count': 1,
        'kv_reserve_gib': 6.0,
        'unified_memory': True,
        'prefill_tok_s': 320.0,
        'cpu_moe_bw_gbs': 32.0,
        'gpu_bw_efficiency': 0.58,
        'launch_overhead_ms': 2.8,
        'cuda_graph_launch_ms': 0.45,
    },
    SPARK: {
        'peak_bw_gbs': 273.0,
        'usable_vram_gib': 121.69,
        'gpu_count': 1,
        'kv_reserve_gib': 10.0,
        'unified_memory': True,
        'prefill_tok_s': 650.0,
        'cpu_moe_bw_gbs': 38.0,
        'gpu_bw_efficiency': 0.62,
        'launch_overhead_ms': 2.4,
        'cuda_graph_launch_ms': 0.35,
    },
}


def hardware_spec(target) -> dict:
    """Return declarative roofline & memory specs for a registered target profile."""
    name = profile(target)
    return dict(HARDWARE_SPECS[name])


# Provisioned memory differs from the usable budget in the roofline model.
# Lab inventory must not become part of the signed image labels in PROFILES.
_LAB_INVENTORY = {
    BLUEZONE: (16376, frozenset({'granite', 'lfm2.5', 'nsys', 'ncu'})),
    SPARK: (131072, frozenset({'mimo'})),
}
_MACHINES = {'amd64': ('x86_64',), 'arm64': ('aarch64', 'arm64')}


@dataclass(frozen=True)
class LabProfile:
    name: str
    machine: tuple[str, ...]
    cuda_arch: str
    expected_gpu_count: int
    vram_mib_per_gpu: int
    capabilities: frozenset[str]

    def check_gpus(self, gpus):
        if len(gpus) != self.expected_gpu_count or len(set(gpus)) != self.expected_gpu_count:
            raise ValueError(f'{self.name} requires {self.expected_gpu_count} distinct GPUs')


def lab_profile(target) -> LabProfile:
    """Resolve a native GPU Lab target without guessing from the available devices."""
    name = profile(target)
    if name not in _LAB_INVENTORY:
        raise ValueError(f'Unsupported GPU Lab target: {name}')
    spec = PROFILES[name]
    return LabProfile(name, _MACHINES[spec['architecture']], spec['sm'], HARDWARE_SPECS[name]['gpu_count'],
                      *_LAB_INVENTORY[name])


def _positive_float(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num <= 0 or num != num or num == float('inf'):
        return None
    return num


def _lookup_catalog_vram_gb(task_input: dict, target_profile: str | None) -> float | None:
    """Best-effort deterministic VRAM lookup from shipped ``pack-catalog.json``."""
    import json
    from . import model_catalog

    subject = (task_input.get('subject') or {}) if isinstance(task_input, dict) else {}
    model = subject.get('model') if isinstance(subject.get('model'), dict) else {}
    pack = model.get('pack') if isinstance(model.get('pack'), dict) else {}
    candidates: list[str] = []
    for raw in (
        model.get('pack_id'),
        pack.get('id'),
        pack.get('pack_id'),
        model.get('model_id'),
        model.get('description'),
        model.get('id'),
        model.get('name'),
        model.get('checkpoint') if isinstance(model.get('checkpoint'), str) else None,
        pack_str := (model.get('pack') if isinstance(model.get('pack'), str) else None),
    ):
        if raw and str(raw).strip():
            norm = str(raw).strip().lower()
            candidates.append(norm)
            if norm.startswith('model/'):
                candidates.append(norm[len('model/'):])
    if not candidates:
        return None

    cat_path = model_catalog.find_pack_catalog_path()
    if cat_path is None:
        return None
    try:
        data = json.loads(cat_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    targets_map = data.get('targets') if isinstance(data, dict) else None
    if not isinstance(targets_map, dict):
        return None

    ordered_targets: list[tuple[str, dict]] = []
    if target_profile and isinstance(targets_map.get(target_profile), dict):
        ordered_targets.append((target_profile, targets_map[target_profile]))
    for tname, tspec in targets_map.items():
        if tname != target_profile and isinstance(tspec, dict):
            ordered_targets.append((tname, tspec))

    for _, tspec in ordered_targets:
        packs = tspec.get('packs')
        if not isinstance(packs, dict):
            continue
        for pack_key, pspec in packs.items():
            if not isinstance(pspec, dict):
                continue
            keys = {str(pack_key).strip().lower()}
            for field in ('pack_id', 'model_id', 'label', 'quant', 'recipe'):
                val = pspec.get(field)
                if val:
                    keys.add(str(val).strip().lower())
            for alias in (pspec.get('aliases') or []):
                if alias:
                    keys.add(str(alias).strip().lower())
            if any(c in keys for c in candidates):
                explicit_vram = _positive_float(pspec.get('vram_gb'))
                if explicit_vram is not None:
                    return explicit_vram
                total_bytes = _positive_float(pspec.get('total_bytes'))
                if total_bytes is not None:
                    return total_bytes / (1024.0 ** 3)

    # Fallback: query live discovered/registered models via model_catalog (covers hosts
    # whose pack-catalog.json entries leave total_bytes unpinned until local GGUF discovery).
    try:
        discovered = model_catalog.build_model_catalog()
    except Exception:
        return None
    models_list = discovered.get('models') if isinstance(discovered, dict) else None
    if not isinstance(models_list, list):
        return None
    for mentry in models_list:
        if not isinstance(mentry, dict):
            continue
        mkeys = set()
        for field in ('model_id', 'id', 'name', 'label'):
            val = mentry.get(field)
            if val:
                norm = str(val).strip().lower()
                mkeys.add(norm)
                if norm.startswith('model/'):
                    mkeys.add(norm[len('model/'):])
        packs = mentry.get('packs') if isinstance(mentry.get('packs'), list) else []
        for p in packs:
            if isinstance(p, dict):
                for field in ('pack_id', 'id', 'label'):
                    val = p.get(field)
                    if val:
                        mkeys.add(str(val).strip().lower())
        if not any(c in mkeys for c in candidates):
            continue
        sizes: list[float] = []
        for p in packs:
            if not isinstance(p, dict):
                continue
            sgb = _positive_float(p.get('size_gb'))
            if sgb is None:
                tb = _positive_float(p.get('total_bytes'))
                if tb is not None:
                    sgb = tb / (1024.0 ** 3)
            if sgb is not None:
                sizes.append(sgb)
        if sizes:
            # Prefer a pack matching any quant hint in candidates, else conservative max.
            for p in packs:
                if isinstance(p, dict) and p.get('quant') and str(p['quant']).strip().lower() in candidates:
                    sgb = _positive_float(p.get('size_gb'))
                    if sgb is not None:
                        return sgb
            return max(sizes)
    return None


def _extract_model_vram_gb(task_input: dict, target_profile: str | None) -> float | None:
    if not isinstance(task_input, dict):
        return None
    ec = task_input.get('execution_constraints') if isinstance(task_input.get('execution_constraints'), dict) else {}
    constraints = task_input.get('constraints') if isinstance(task_input.get('constraints'), dict) else {}
    subject = task_input.get('subject') if isinstance(task_input.get('subject'), dict) else {}
    model = subject.get('model') if isinstance(subject.get('model'), dict) else {}
    pack = model.get('pack') if isinstance(model.get('pack'), dict) else {}
    mprofile = model.get('profile') if isinstance(model.get('profile'), dict) else {}

    for raw in (
        constraints.get('model_vram_gb'),
        ec.get('model_vram_gb'),
        model.get('vram_gb'),
        model.get('model_vram_gb'),
        model.get('size_gb'),
        pack.get('vram_gb'),
        pack.get('size_gb'),
        mprofile.get('vram_gb'),
        mprofile.get('size_gb'),
    ):
        val = _positive_float(raw)
        if val is not None:
            return val

    for raw_bytes in (
        pack.get('total_bytes'),
        model.get('total_bytes'),
        model.get('size_bytes'),
        mprofile.get('total_bytes'),
    ):
        bval = _positive_float(raw_bytes)
        if bval is not None:
            return bval / (1024.0 ** 3)

    return _lookup_catalog_vram_gb(task_input, target_profile)


def residency_context(task_input, *, model_vram_gb=None, target_profile=None) -> dict:
    """Resolve deterministic memory-residency regime for a task and target profile."""
    ti = task_input if isinstance(task_input, dict) else {}
    ec = ti.get('execution_constraints') if isinstance(ti.get('execution_constraints'), dict) else {}
    constraints = ti.get('constraints') if isinstance(ti.get('constraints'), dict) else {}

    explicit_resident = None
    if isinstance(constraints.get('model_fully_resident'), bool):
        explicit_resident = constraints['model_fully_resident']
    elif isinstance(ec.get('model_fully_resident'), bool):
        explicit_resident = ec['model_fully_resident']

    resolved_target = target_profile
    if resolved_target is None:
        from . import requirements as req
        tinfo = req.target_info(ti)
        resolved_target = tinfo.get('profile') if isinstance(tinfo, dict) else None

    target_budget = None
    if isinstance(resolved_target, str) and resolved_target in HARDWARE_SPECS:
        spec = HARDWARE_SPECS[resolved_target]
        target_budget = float(spec['usable_vram_gib']) - float(spec['kv_reserve_gib'])

    resolved_vram = _positive_float(model_vram_gb)
    if resolved_vram is None:
        resolved_vram = _extract_model_vram_gb(ti, resolved_target)

    margin = (target_budget - resolved_vram) if (target_budget is not None and resolved_vram is not None) else None

    if explicit_resident is not None:
        fully_resident = explicit_resident
        regime = 'resident' if explicit_resident else 'out_of_core'
    elif target_budget is not None and resolved_vram is not None:
        fully_resident = bool(resolved_vram <= target_budget)
        regime = 'resident' if fully_resident else 'out_of_core'
    else:
        fully_resident = None
        regime = 'unknown'

    return {
        'model_fully_resident': fully_resident,
        'regime': regime,
        'model_vram_gb': round(resolved_vram, 2) if resolved_vram is not None else None,
        'target_vram_budget_gb': round(target_budget, 2) if target_budget is not None else None,
        'margin_gb': round(margin, 2) if margin is not None else None,
    }
