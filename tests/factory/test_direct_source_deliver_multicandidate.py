import json
import subprocess
from pathlib import Path

import pytest

from jiuwenswarm.factory import lab_build, lab_manager, scheduler_direct
from jiuwenswarm.factory.store import Store


def _init_repo(root: Path) -> tuple[str, str]:
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'init', '-q'], cwd=root, check=True)
    subprocess.run(['git', 'config', 'user.email', 'test@example.invalid'], cwd=root, check=True)
    subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=root, check=True)
    (root / 'kernel.cu').write_text('int f() { return 1; }\n', encoding='utf-8')
    subprocess.run(['git', 'add', 'kernel.cu'], cwd=root, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'base'], cwd=root, check=True)
    base = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    (root / 'kernel.cu').write_text('int f() { return 2; }\n', encoding='utf-8')
    subprocess.run(['git', 'add', 'kernel.cu'], cwd=root, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'c1'], cwd=root, check=True)
    tree = subprocess.check_output(['git', 'rev-parse', 'HEAD^{tree}'], cwd=root, text=True).strip()
    return base, tree


@pytest.mark.parametrize('shared_stock', [True, False])
def test_direct_source_deliver_handles_multicandidate_shared_stock(tmp_path: Path, monkeypatch, shared_stock):
    repo = tmp_path / 'repo'
    base, head_tree = _init_repo(repo)
    home = tmp_path / 'home'
    store = Store(home)
    try:
        contract = {
            'schema': 'factory.contract/2',
            'contract_id': 'c-multi',
            'subject': {'engine': {'name': 'llama.cpp'}},
            'target': {'profile': 'bluezone-sm89'},
            'arms': [
                {'id': 'stock', 'role': 'baseline'},
                {'id': 'parent', 'role': 'reference'},
                {'id': 'candidate-1', 'role': 'candidate'},
                {'id': 'candidate-2', 'role': 'candidate'},
            ],
            'measurement': {'metrics': {'decode': {'unit': 'tokens/s'}}},
            'workload': {'requests': [{'id': 'prompt'}]},
            'correctness': {
                'checks': [
                    {'id': 'parity', 'does': 'Check candidate parity.',
                     'applies_to': ['stock', 'parent', 'candidate-1', 'candidate-2']},
                ]
            },
        }
        constraints = {'lab_delivery': 'custody'}
        source = {'subpath': 'llama.cpp.git', 'pre_integration_commit': base}
        if shared_stock:
            constraints['shared_stock_policy'] = {'mode': 'reuse_compatible_or_measure_once', 'owner': 'lab_manager'}
        else:
            contract['correctness']['checks'][0]['applies_to'].remove('parent')
            stock_tree = lab_build._git(repo, 'rev-parse', base + '^{tree}')
            source['baseline_subject'] = dict(kind='source', identity=dict(base_commit=base, head_tree=stock_tree))
        store.create_task({
            'task_id': 't-multi',
            'objective': 'Multi-candidate direct custody test.',
            'contract_id': 'c-multi',
            'constraints': constraints,
            'allowed_effects': ['workspace.read', 'workspace.write'],
            'target': 'bluezone-sm89',
            'budget': {'max_steps': 16},
            'source': source,
        })
        store.put_artifact('t-multi', 'contract:c-multi', json.dumps(contract).encode('utf-8'), 'application/json', None)
        node = {
            'node_id': 'deliver_candidate_2',
            'kind': 'deliver',
            'state': 'ready',
            'final_contract': 'final-c2',
            'check': {'outputs': [{'name': 'lab_request', 'kind': 'lab_request'}]},
            'objective': 'Deliver candidate 2',
        }
        fake_receipt = {'checkout': str(repo), 'base_commit': base, 'head_tree': head_tree, 'diff_sha256': 'a' * 64}
        monkeypatch.setattr(scheduler_direct, '_upstream_diff_receipt', lambda *_: fake_receipt)
        from jiuwenswarm.factory import final_binding, scheduler as _sched
        monkeypatch.setattr(final_binding, 'frozen_binding', lambda *_: None)
        monkeypatch.setattr(_sched, 'bind_dispatch', lambda *_: {'node_id': 'deliver_candidate_2', 'digest': 'd' * 64, 'final_digest': 'f' * 64})

        lm = lab_manager.LabManager(store)
        monkeypatch.setattr(lm, '_contract', lambda task, cid: (contract, '0' * 64))
        monkeypatch.setattr(lm, '_delivery_dispatch', lambda tid, nid, ret, actor_node=None: {
            'node_id': nid, 'dispatch': 'd' * 64, 'final_digest': 'f' * 64,
        })

        res = scheduler_direct.try_direct_source_deliver(store, 't-multi', node, manager=lm)
        assert res is not None and res['mode'] == 'direct_source_deliver'
        pkg = json.loads(store.artifact_bytes('t-multi', f"lab-package:{res['package_id']}"))
        assert list(pkg['lab_task']['arms'].keys()) == ['candidate-2']
        tests = pkg['lab_task']['tests']
        assert sorted(test['id'] for test in tests) == ['measure', 'parity']
        parity = next(test for test in tests if test['id'] == 'parity')
        assert parity['check'] == 'parity'
        assert parity['arms'] == ['candidate-2']
        measure = next(test for test in tests if test['id'] == 'measure')
        assert measure['arms'] == ['candidate-2']
        assert measure['measure'] == ['decode']
        assert measure['requests'] == ['prompt']
        assert lab_manager.direct_source_package(pkg) is True
        aid = pkg['subjects']['candidate']['identity']['artifact_id']
        art = store.read_artifact('t-multi', aid)
        doc = lab_build.read_bundle(store.home / art['location'])
        assert doc['source'].get('base_bundle')
    finally:
        store.close()
