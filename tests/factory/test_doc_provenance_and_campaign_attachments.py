"""Seeded negative controls (T4-D §4, controls 1-11) for explicit document citation
provenance (Shape B) and managed campaign attachment staging/forwarding (Shape 2).
"""
from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
CLI = REPO / 'system-ontology' / 'compiler' / 'intent_compile.py'
CHECK_CORE = REPO / 'system-ontology' / 'compiler' / 'scripts' / 'check_core.py'
ONTOLOGY = REPO / 'system-ontology'
MUSE_TARGET = 'spec/muse-spark-open-on-dgx-spark/target'

# Use 'characterize' for minimal citation fixtures so checks focus on citation provenance
# rather than unrelated multi-arm engine-change boilerplate.
BASE_REQUEST_TEXT = (
    'Characterize baseline latency and memory usage for Muse Spark Open NVFP4 on DGX Spark '
    'with prompt cache disabled and greedy seed 1234. Keep all existing runtime settings unchanged.'
)

OVERLAPPING_LINE = 'KV cache budget is fixed across all decoding phases.'
DOC_A_UNIQUE_C1 = 'Peak VRAM cap is 4 GiB for temporary scratch buffers.'
DOC_A_UNIQUE_C2 = 'Adaptive compres-\nsion preserves token order at batch size four.'
DOC_A_UNIQUE_C2_JOINED = 'Adaptive compression preserves token order at batch size four.'
DOC_B_UNIQUE_C1 = 'Secondary thermal throttling starts at 83 Celsius steady state.'
DIRTY_PROSE_QUOTE = 'Reference runner helper.cpp requires --batch-tile for reproducible timing.'
HOST_PATH_QUOTE = r'See C:\Users\alice\private\trace.log for local capture details.'


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, '-B', str(CLI), *args],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        encoding='utf-8',
    )


def _run_check_core(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, '-B', str(CHECK_CORE), *args],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        encoding='utf-8',
    )


def _dump_yaml(path: Path, data: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8', newline='\n')


def _sha256_raw(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_lf(data: bytes) -> str:
    return hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest()


def _make_minimal_pdf(pages: list[str], *, min_bytes: int = 0) -> bytes:
    """Pure-Python valid PDF 1.4 generator with extractable Helvetica text streams."""
    def _esc(text: str) -> str:
        return text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')

    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font
    page_ids: list[int] = []
    content_ids: list[int] = []
    for i, _ in enumerate(pages):
        page_ids.append(4 + i * 2)
        content_ids.append(5 + i * 2)

    objects.append(b'<< /Type /Catalog /Pages 2 0 R >>')
    kids = ' '.join(f'{pid} 0 R' for pid in page_ids)
    objects.append(f'<< /Type /Pages /Kids [ {kids} ] /Count {len(pages)} >>'.encode('ascii'))
    objects.append(b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>')

    for i, body in enumerate(pages):
        pid = page_ids[i]
        cid = content_ids[i]
        objects.append(
            f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] '
            f'/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>'.encode('ascii')
        )
        lines = [ln for ln in body.splitlines()] or ['']
        stream_parts = ['BT /F1 11 Tf 48 740 Td 14 TL']
        for idx, line in enumerate(lines):
            if idx > 0:
                stream_parts.append('T*')
            stream_parts.append(f'({_esc(line)}) Tj')
        stream_parts.append('ET')
        stream = '\n'.join(stream_parts).encode('latin-1', errors='replace')
        objects.append(
            f'<< /Length {len(stream)} >>\nstream\n'.encode('ascii') + stream + b'\nendstream'
        )

    out = bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n')
    offsets = [0]
    for obj_num, payload in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f'{obj_num} 0 obj\n'.encode('ascii'))
        out.extend(payload)
        out.extend(b'\nendobj\n')

    if min_bytes and len(out) < min_bytes:
        # Valid PDF comment lines before xref do not change object offsets.
        pad_needed = min_bytes - len(out) + 128
        line = b'% ' + (b'P' * 76) + b'\n'
        while pad_needed > 0:
            out.extend(line)
            pad_needed -= len(line)

    xref_pos = len(out)
    out.extend(f'xref\n0 {len(offsets)}\n'.encode('ascii'))
    out.extend(b'0000000000 65535 f \n')
    for off in offsets[1:]:
        out.extend(f'{off:010d} 00000 n \n'.encode('ascii'))
    out.extend(
        f'trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n'.encode('ascii')
    )
    return bytes(out)


def _try_symlink(link_path: Path, target_path: Path, *, target_is_directory: bool = False) -> None:
    try:
        link_path.symlink_to(target_path, target_is_directory=target_is_directory)
    except OSError as exc:
        if os.name == 'nt' and getattr(exc, 'winerror', None) == 1314:
            if target_is_directory:
                import _winapi
                _winapi.CreateJunction(str(target_path), str(link_path))
                return
            pytest.skip('Windows host lacks file symlink privilege (WinError 1314); run on Bluezone Linux')
        raise


def _base_char_decision(req_id: str, extra_obligations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    obs: list[dict[str, Any]] = [
        {
            'id': 'O1',
            'form': 'report',
            'statement': 'Report whether the unchanged engine loads the model and completes the workload.',
            'from': {'origin': 'kind', 'item': 'CHAR-COMPLETES'},
            'observe': 'model load and workload completion status',
            'arms': ['reference'],
            'judged_by': 'inspection',
            'verdict': {'none': 'Report-only baseline check.', 'who_could': 'lab operator', 'instrument': 'bench runner'},
        },
        {
            'id': 'O2',
            'form': 'report',
            'statement': 'Report latency and repeatability spread across repeated reference runs.',
            'from': {'origin': 'kind', 'item': 'CHAR-REPEAT'},
            'observe': 'repeated run spread and bit-for-bit token repeatability',
            'arms': ['reference'],
            'judged_by': 'measurement',
            'verdict': {'none': 'Report-only repeatability check.', 'who_could': 'lab operator', 'instrument': 'bench runner'},
        },
        {
            'id': 'O3',
            'form': 'provide',
            'statement': 'Collect comparable baseline evidence for arm reference covering c-mem and c-ttft.',
            'from': {'origin': 'kind', 'item': 'EVIDENCE'},
            'deliverable': {'kind': 'evidence', 'verifies': ['c-mem', 'c-ttft']},
            'arms': ['reference'],
            'judged_by': 'inspection',
            'verdict': {'rule': 'Evidence passes ontology validation.', 'instrument': 'ontology validator'},
        },
        {
            'id': 'O4',
            'form': 'report',
            'statement': 'Report c-ttft on arm reference.',
            'from': {'origin': 'kind', 'item': 'CHAR-REPORT', 'requirement': 'c-ttft'},
            'observe': 'TTFT on reference arm',
            'arms': ['reference'],
            'judged_by': 'measurement',
            'verdict': {'none': 'Report-only measurement.', 'who_could': 'target owner', 'instrument': 'external timer'},
            'depends_on': ['O3'],
        },
        {
            'id': 'O5',
            'form': 'report',
            'statement': 'Report c-mem on arm reference.',
            'from': {'origin': 'kind', 'item': 'CHAR-REPORT', 'requirement': 'c-mem'},
            'observe': 'peak memory on reference arm',
            'arms': ['reference'],
            'judged_by': 'measurement',
            'verdict': {'none': 'Report-only measurement.', 'who_could': 'target owner', 'instrument': 'cgroup monitor'},
            'depends_on': ['O3'],
        },
    ]
    if extra_obligations:
        obs.extend(extra_obligations)
    return {
        'schema': 'intent.decision/1',
        'request_id': req_id,
        'written_by': {'agent': 'test', 'instructions': 'test'},
        'objective': {
            'kind': 'characterize',
            'in_target_terms': {
                'requirements': ['c-ttft', 'c-mem'],
                'observed_by': 'reference',
            },
        },
        'scope': {
            'parts': [
                {'node_type': 'memory-planning', 'role': 'relied_on', 'why': 'Tracks baseline memory capacity.'},
            ],
        },
        'arms': {
            'list': [
                {'id': 'reference', 'settings': 'Pinned baseline engine, prompt cache disabled, greedy seed 1234.'},
            ],
            'recorded_settings': ['memory-planning: baseline memory budget tracking'],
        },
        'not_observed': [
            {'requirement': rid, 'because': 'Out of scope for this minimal characterization fixture.'}
            for rid in ('c-context', 'c-decode', 'c-peak', 'c-quality')
        ],
        'obligations': obs,
    }


def _grounded_two_doc_work(
    tmp_path: Path,
    *,
    doc_a_extra_c1: str = '',
    doc_a_extra_c2: str = '',
    doc_b_extra: str = '',
    inline_doc_b: bool = False,
) -> tuple[Path, dict[str, dict[str, Any]]]:
    """Create a grounded work dir with multi-chunk doc-a and doc-b (chunked or inline)."""
    docs_dir = tmp_path / 'inputs'
    docs_dir.mkdir(parents=True, exist_ok=True)
    # Force chunking: CHUNK_TARGET_CHARS = 10000, INLINE_DOC_CHAR_LIMIT = 3000.
    filler_1 = ('Baseline measurement paragraph. ' * 290).strip()
    filler_2 = ('Additional runtime observation line. ' * 290).strip()
    doc_a_text = (
        f'# Section One\n\n{OVERLAPPING_LINE}\n\n{DOC_A_UNIQUE_C1}\n\n{doc_a_extra_c1}\n\n{filler_1}\n\n'
        f'# Section Two\n\n{DOC_A_UNIQUE_C2}\n\n{doc_a_extra_c2}\n\n{filler_2}\n'
    )
    doc_a_path = docs_dir / 'doc-a.md'
    doc_a_path.write_text(doc_a_text, encoding='utf-8', newline='\n')

    if inline_doc_b:
        doc_b_text = f'# Brief Note\n\n{OVERLAPPING_LINE}\n\n{DOC_B_UNIQUE_C1}\n\n{doc_b_extra}\n'
    else:
        doc_b_text = f'# Other Spec\n\n{OVERLAPPING_LINE}\n\n{DOC_B_UNIQUE_C1}\n\n{doc_b_extra}\n\n{filler_1}\n'
    doc_b_path = docs_dir / 'doc-b.md'
    doc_b_path.write_text(doc_b_text, encoding='utf-8', newline='\n')

    work = tmp_path / 'work'
    g = _run_cli(
        'ground',
        '--target', MUSE_TARGET,
        '--id', 'doc-prov-test',
        '--text', BASE_REQUEST_TEXT,
        '--doc', f'doc-a:design_spec={doc_a_path}',
        '--doc', f'doc-b:reference={doc_b_path}',
        '--out-dir', str(work),
    )
    assert g.returncode == 0, g.stdout + g.stderr
    req = json.loads((work / 'request.json').read_text(encoding='utf-8'))
    by_id = {d['id']: d for d in req['workspace_resources']['documents']}
    return work, by_id


def _doc_ob(
    oid: str,
    doc_id: str,
    chunk_id: str,
    quote: str,
    *,
    sha256: str | None = None,
    locator: str | None = None,
) -> dict[str, Any]:
    dc: dict[str, Any] = {'doc_id': doc_id, 'chunk_id': chunk_id, 'quote': quote}
    if sha256 is not None:
        dc['sha256'] = sha256
    if locator is not None:
        dc['locator'] = locator
    return {
        'id': oid,
        'form': 'report',
        'statement': 'Report constraint cited verbatim from attached reference document.',
        'from': {'origin': 'document', 'doc': dc},
        'observe': 'constraint conformance on reference arm',
        'arms': ['reference'],
        'judged_by': 'inspection',
        'verdict': {'none': 'Document citation report.', 'who_could': 'operator', 'instrument': 'doc checker'},
    }


def _make_base_contract_with_doc_citation(tmp_path: Path) -> tuple[Path, dict[str, Any], dict[str, dict[str, Any]]]:
    work, docs = _grounded_two_doc_work(tmp_path, inline_doc_b=True)
    dec = _base_char_decision('doc-prov-test', [_doc_ob('O6', 'doc-a', 'C2', DOC_A_UNIQUE_C2_JOINED)])
    _dump_yaml(work / 'decision.yaml', dec)
    v = _run_cli('verify', '--work-dir', str(work), '--allow-undigested-docs')
    assert v.returncode == 0, v.stdout + v.stderr
    contract = yaml.safe_load((work / 'contract.yaml').read_text(encoding='utf-8'))
    return work, contract, docs


# ---------------------------------------------------------------------------
# Controls 1-10: Document Citation Provenance
# ---------------------------------------------------------------------------

def test_control_01_cross_doc_misattribution_fails(tmp_path: Path) -> None:
    work, _ = _grounded_two_doc_work(tmp_path)
    dec = _base_char_decision('doc-prov-test', [_doc_ob('O6', 'doc-b', 'C1', DOC_A_UNIQUE_C1)])
    _dump_yaml(work / 'decision.yaml', dec)
    v = _run_cli('verify', '--work-dir', str(work), '--allow-undigested-docs')
    assert v.returncode != 0
    assert '[SOURCE] /obligations/5/from/doc/quote' in v.stdout, v.stdout + v.stderr
    assert 'doc-a' not in v.stdout, 'cross-doc search leaked doc-a into doc-b diagnostic'


def test_control_02_wrong_chunk_same_doc_hints_same_doc_only(tmp_path: Path) -> None:
    work, _ = _grounded_two_doc_work(tmp_path)
    dec = _base_char_decision('doc-prov-test', [_doc_ob('O6', 'doc-a', 'C1', DOC_A_UNIQUE_C2_JOINED)])
    _dump_yaml(work / 'decision.yaml', dec)
    v = _run_cli('verify', '--work-dir', str(work), '--allow-undigested-docs')
    assert v.returncode != 0
    assert '[SOURCE] /obligations/5/from/doc/quote' in v.stdout, v.stdout + v.stderr
    assert 'doc-a C2' in v.stdout, v.stdout
    assert 'doc-b' not in v.stdout, v.stdout


def test_control_03_mutated_digest_rejected_everywhere(tmp_path: Path) -> None:
    from jiuwenswarm.factory import ai_planner

    work, contract, docs = _make_base_contract_with_doc_citation(tmp_path)
    good_sha = docs['doc-a']['sha256']
    bad_sha = ('0' if good_sha[0] != '0' else '1') + good_sha[1:]

    # 3a. decision.yaml with flipped digest -> assemble_core fails closed
    dec_bad = _base_char_decision('doc-prov-test', [_doc_ob('O6', 'doc-a', 'C2', DOC_A_UNIQUE_C2_JOINED, sha256=bad_sha)])
    _dump_yaml(work / 'decision.yaml', dec_bad)
    v = _run_cli('verify', '--work-dir', str(work), '--allow-undigested-docs')
    assert v.returncode != 0
    assert '[SOURCE]' in (v.stdout + v.stderr) and 'sha256' in (v.stdout + v.stderr)

    # 3b. direct contract.yaml with flipped digest -> check_core fails
    contract_bad = copy.deepcopy(contract)
    contract_bad['obligations'][5]['from']['doc']['sha256'] = bad_sha
    bad_c_path = work / 'contract-bad.yaml'
    _dump_yaml(bad_c_path, contract_bad)
    chk = _run_check_core(
        '--request', str(work / 'request.json'),
        '--contract', str(bad_c_path),
        '--ontology', str(ONTOLOGY),
        '--work-dir', str(work),
        '--quiet',
    )
    assert chk.returncode != 0
    assert '[SOURCE] /obligations/5/from/doc/sha256' in chk.stdout, chk.stdout + chk.stderr

    # 3c. ai_planner.admit_contract refuses digest mismatch with typed code
    refusal = ai_planner.admit_contract(contract_bad)
    assert refusal['admitted'] is False
    codes = {r['code'] for r in refusal['reasons']}
    assert 'document_citation_mismatch' in codes, refusal

    # 3d. ai_planner.admit_contract refuses dangling doc_id
    contract_dangling = copy.deepcopy(contract)
    contract_dangling['obligations'][5]['from']['doc']['doc_id'] = 'missing-doc'
    refusal2 = ai_planner.admit_contract(contract_dangling)
    assert refusal2['admitted'] is False
    assert 'document_citation_mismatch' in {r['code'] for r in refusal2['reasons']}, refusal2


def test_control_04_mutated_chunk_payload_post_ground_fails(tmp_path: Path) -> None:
    work, contract, _ = _make_base_contract_with_doc_citation(tmp_path)
    chunk_file = work / 'extracted_docs' / 'doc-a.chunks.json'
    payload = json.loads(chunk_file.read_text(encoding='utf-8'))
    assert 'source_sha256' in payload, 'ground_core must stamp source_sha256 in chunk payload'

    # Flip source_sha256 inside chunks.json without touching request.json
    orig_sha = payload['source_sha256']
    payload['source_sha256'] = ('a' if orig_sha[0] != 'a' else 'b') + orig_sha[1:]
    chunk_file.write_text(json.dumps(payload, indent=1), encoding='utf-8')
    chk1 = _run_check_core(
        '--request', str(work / 'request.json'),
        '--contract', str(work / 'contract.yaml'),
        '--ontology', str(ONTOLOGY),
        '--work-dir', str(work),
        '--quiet',
    )
    assert chk1.returncode != 0
    assert '[SOURCE] /obligations/5/from/doc/sha256' in chk1.stdout, chk1.stdout

    # Restore source_sha256 but mutate chunk text
    payload['source_sha256'] = orig_sha
    for ch in payload['chunks']:
        ch['text'] = ch['text'].replace(DOC_A_UNIQUE_C2, 'Tampered text after ground step.')
    chunk_file.write_text(json.dumps(payload, indent=1), encoding='utf-8')
    chk2 = _run_check_core(
        '--request', str(work / 'request.json'),
        '--contract', str(work / 'contract.yaml'),
        '--ontology', str(ONTOLOGY),
        '--work-dir', str(work),
        '--quiet',
    )
    assert chk2.returncode != 0
    assert '[SOURCE] /obligations/5/from/doc/quote' in chk2.stdout, chk2.stdout


def test_control_05_renamed_chunk_file_swap_fails(tmp_path: Path) -> None:
    work, docs = _grounded_two_doc_work(tmp_path)
    chunk_a = work / 'extracted_docs' / 'doc-a.chunks.json'
    chunk_b = work / 'extracted_docs' / 'doc-b.chunks.json'
    payload_a = json.loads(chunk_a.read_text(encoding='utf-8'))
    # Spoof source_sha256 to doc-b's digest while keeping doc_id == 'doc-a'
    payload_a['source_sha256'] = docs['doc-b']['sha256']
    chunk_b.write_text(json.dumps(payload_a, indent=1), encoding='utf-8')

    dec = _base_char_decision('doc-prov-test', [_doc_ob('O6', 'doc-b', 'C1', DOC_A_UNIQUE_C1)])
    _dump_yaml(work / 'decision.yaml', dec)
    v = _run_cli('verify', '--work-dir', str(work), '--allow-undigested-docs')
    assert v.returncode != 0
    assert '[SOURCE]' in v.stdout and 'doc_id' in v.stdout, v.stdout


def test_control_06_symlink_escape_extracted_docs_and_staging_rejected(tmp_path: Path) -> None:
    from jiuwenswarm.factory import attachments

    # 6a. Symlinked chunk file inside extracted_docs/
    work, _, _ = _make_base_contract_with_doc_citation(tmp_path)
    outside = tmp_path / 'outside.chunks.json'
    chunk_a = work / 'extracted_docs' / 'doc-a.chunks.json'
    outside.write_text(chunk_a.read_text(encoding='utf-8'), encoding='utf-8')
    chunk_a.unlink()
    _try_symlink(chunk_a, outside)

    chk = _run_check_core(
        '--request', str(work / 'request.json'),
        '--contract', str(work / 'contract.yaml'),
        '--ontology', str(ONTOLOGY),
        '--work-dir', str(work),
        '--quiet',
    )
    assert chk.returncode != 0
    assert '[SOURCE]' in chk.stdout, chk.stdout

    # 6b. Symlink inside .attachments/sha256/ and <campaign_id>/attachments/
    wave_root = tmp_path / 'waves'
    md_bytes = (f'# Spec\n{DOC_A_UNIQUE_C1}\n' * 100).encode('utf-8')
    staged = attachments.stage_campaign_attachments(
        wave_root,
        {'docs': [{'filename': 'spec.md', 'id': 'spec-a', 'role': 'design_spec', 'content': md_bytes.decode('utf-8')}]},
    )
    entry = staged[0]
    blob_path = wave_root / '.attachments' / 'sha256' / f'{entry["sha256"]}.md'
    outside_blob = tmp_path / 'outside.md'
    outside_blob.write_bytes(md_bytes)
    os.chmod(blob_path, stat.S_IREAD | stat.S_IWRITE)
    blob_path.unlink()
    _try_symlink(blob_path, outside_blob)
    with pytest.raises(ValueError):
        attachments.materialize_campaign_attachments(wave_root, 'crun-000000000001', [
            {k: entry[k] for k in ('id', 'role', 'format', 'sha256', 'size_bytes')}
        ])

    # Fresh staging dir with symlink inside <campaign_id>/attachments/
    camp_att_dir = wave_root / 'crun-000000000002' / 'attachments'
    camp_att_dir.mkdir(parents=True)
    _try_symlink(camp_att_dir / 'spec-a.md', outside_blob)
    with pytest.raises(ValueError):
        attachments.resolve_campaign_attachment_files(wave_root, 'crun-000000000002', [
            {k: entry[k] for k in ('id', 'role', 'format', 'sha256', 'size_bytes')}
        ])


def test_control_06_staging_dir_junction_rejected(tmp_path: Path) -> None:
    """Real directory symlink / NTFS junction escape inside staging root is rejected."""
    from jiuwenswarm.factory import attachments

    wave_root = tmp_path / 'waves'
    md_bytes = (f'# Spec\n{DOC_A_UNIQUE_C1}\n' * 100).encode('utf-8')
    staged = attachments.stage_campaign_attachments(
        wave_root,
        {'docs': [{'filename': 'spec.md', 'id': 'spec-a', 'role': 'design_spec', 'content': md_bytes.decode('utf-8')}]},
    )
    entry = {k: staged[0][k] for k in ('id', 'role', 'format', 'sha256', 'size_bytes')}
    outside_dir = tmp_path / 'outside-dir'
    outside_dir.mkdir()
    (outside_dir / 'spec-a.md').write_bytes(md_bytes)
    camp_dir = wave_root / 'crun-000000000009'
    camp_dir.mkdir(parents=True)
    _try_symlink(camp_dir / 'attachments', outside_dir, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink|junction|escape'):
        attachments.resolve_campaign_attachment_files(wave_root, 'crun-000000000009', [entry])


def test_control_07_doc_only_quote_under_non_doc_origin_fails(tmp_path: Path) -> None:
    work, _ = _grounded_two_doc_work(tmp_path)
    dec_req = _base_char_decision('doc-prov-test', [
        {
            'id': 'O6',
            'form': 'report',
            'statement': 'Attempt to cite doc-only text as request quote.',
            'from': {'origin': 'request', 'quote': DOC_A_UNIQUE_C1},
            'observe': 'request conformance',
            'arms': ['reference'],
            'judged_by': 'inspection',
            'verdict': {'none': 'Report-only.', 'who_could': 'operator', 'instrument': 'checker'},
        },
    ])
    _dump_yaml(work / 'decision.yaml', dec_req)
    v1 = _run_cli('verify', '--work-dir', str(work), '--allow-undigested-docs')
    assert v1.returncode != 0
    assert '[SOURCE] /obligations/5/from/quote' in v1.stdout, v1.stdout

    dec_tr = _base_char_decision('doc-prov-test', [
        {
            'id': 'O6',
            'form': 'report',
            'statement': 'Attempt to cite doc-only text as target_requirement quote.',
            'from': {'origin': 'target_requirement', 'requirement': 'c-ttft', 'as': 'report', 'quote': DOC_A_UNIQUE_C1},
            'observe': 'TTFT',
            'arms': ['reference'],
            'judged_by': 'measurement',
            'verdict': {'none': 'Report-only.', 'who_could': 'operator', 'instrument': 'timer'},
            'depends_on': ['O3'],
        },
    ])
    _dump_yaml(work / 'decision.yaml', dec_tr)
    v2 = _run_cli('verify', '--work-dir', str(work), '--allow-undigested-docs')
    assert v2.returncode != 0
    assert '[SOURCE] /obligations/5/from/quote' in v2.stdout, v2.stdout


def test_control_08_request_only_invariants_preserved(tmp_path: Path) -> None:
    work = tmp_path / 'change-req'
    text = (
        'Add an optional startup preloading change to Muse Spark Open NVFP4 on DGX Spark '
        '(default off) to reduce TTFT while preserving off-mode parity and non-regression '
        'on memory, context, and quality: optional startup preloading of top-frequency MoE '
        'experts into the GPU expert cache (residency-policy).'
    )
    doc_path = tmp_path / 'extra.md'
    doc_path.write_text(f'# Notes\n\n{DOC_A_UNIQUE_C1}\n', encoding='utf-8', newline='\n')
    g = _run_cli(
        'ground', '--target', MUSE_TARGET, '--id', 'req-only-test',
        '--text', text, '--doc', f'doc-a:reference={doc_path}', '--out-dir', str(work),
    )
    assert g.returncode == 0, g.stdout + g.stderr

    # 8a. OPT-ON using origin: document must fail
    dec_opt = {
        'schema': 'intent.decision/1',
        'request_id': 'req-only-test',
        'written_by': {'agent': 'test', 'instructions': 'test'},
        'objective': {
            'kind': 'change',
            'in_target_terms': {
                'requirements': ['c-ttft'], 'aims_at': 'c-ttft', 'relation': 'below_ref',
                'optional': True, 'changes': [{'part': 'residency-policy', 'form_added': 'a preloaded list'}],
            },
            'mechanism': 'mech/hot-expert-residency',
            'because': ['M1'],
        },
        'scope': {
            'means_bounded_by': 'U-allowed',
            'parts': [
                {'node_type': 'residency-policy', 'role': 'changed', 'change': {'form_added': 'a preloaded list'}, 'stays': {'choices': ['evictable vs pinned'], 'because_quote': DOC_A_UNIQUE_C1}},
                {'node_type': 'expert-cache', 'role': 'relied_on', 'why': 'Stores experts.'},
            ],
        },
        'arms': {
            'list': [
                {'id': 'reference', 'settings': 'Pinned base engine, greedy seed 1234.'},
                {'id': 'off', 'settings': 'Patched engine, preloading "off".'},
                {'id': 'on', 'settings': 'Patched engine, preloading "on".'},
            ],
            'held_equal': ['DGX Spark, NVFP4 checkpoint, greedy seed 1234.'],
        },
        'not_observed': [
            {'requirement': rid, 'because': 'Out of scope.'} for rid in ('c-context', 'c-decode', 'c-peak', 'c-quality')
        ],
        'obligations': [
            {'id': 'O1', 'form': 'provide', 'statement': 'Provide source change.', 'from': {'origin': 'kind', 'item': 'SOURCE'}, 'deliverable': {'kind': 'source_change'}, 'judged_by': 'inspection', 'verdict': {'rule': 'Applies cleanly.', 'instrument': 'git apply'}},
            {'id': 'O2', 'form': 'provide', 'statement': 'Build engine.', 'from': {'origin': 'kind', 'item': 'BUILD'}, 'deliverable': {'kind': 'build'}, 'judged_by': 'inspection', 'verdict': {'rule': 'Builds cleanly.', 'instrument': 'build probe'}, 'depends_on': ['O1']},
            {'id': 'O3', 'form': 'provide', 'statement': 'Collect evidence.', 'from': {'origin': 'kind', 'item': 'EVIDENCE'}, 'deliverable': {'kind': 'evidence', 'per_arm': True, 'verifies': ['c-mem', 'c-ttft']}, 'arms': ['reference', 'off', 'on'], 'judged_by': 'inspection', 'verdict': {'rule': 'Valid evidence.', 'instrument': 'ontology validator'}, 'depends_on': ['O2']},
            {'id': 'O4', 'form': 'invariant', 'statement': 'Off matches reference.', 'from': {'origin': 'kind', 'item': 'OPT-OFF'}, 'observe': 'greedy tokens', 'arms': ['off', 'reference'], 'level': 'within_ref_spread', 'judged_by': 'comparison', 'verdict': {'rule': 'Matches reference.', 'instrument': 'token comparator'}, 'depends_on': ['O3']},
            {'id': 'O5', 'form': 'bound', 'statement': 'Preloading runs on arm on vs off.', 'from': {'origin': 'document', 'item': 'OPT-ON', 'doc': {'doc_id': 'doc-a', 'chunk_id': 'C1', 'quote': DOC_A_UNIQUE_C1}}, 'bound': {'relation': 'holds'}, 'observe': 'preloaded count', 'arms': ['on', 'off'], 'judged_by': 'comparison', 'verdict': {'rule': 'Non-zero preloaded experts.', 'instrument': 'startup counter'}, 'depends_on': ['O3']},
            {'id': 'O6', 'form': 'bound', 'statement': 'Reduce TTFT below reference.', 'from': {'origin': 'target_requirement', 'requirement': 'c-ttft', 'as': 'aim'}, 'bound': {'relation': 'below_ref', 'basis': 'relative_to_ref', 'quantity': 'ttft', 'against': 'reference'}, 'observe': 'TTFT', 'arms': ['on', 'reference'], 'judged_by': 'measurement', 'verdict': {'rule': 'TTFT below reference.', 'instrument': 'timer'}, 'depends_on': ['O3']},
            {'id': 'O7', 'form': 'bound', 'statement': 'Memory non-regression.', 'from': {'origin': 'target_requirement', 'requirement': 'c-mem', 'as': 'guard'}, 'bound': {'relation': 'no_worse_than_ref', 'basis': 'relative_to_ref', 'quantity': 'memory_budget', 'against': 'reference'}, 'observe': 'memory', 'arms': ['off', 'on', 'reference'], 'judged_by': 'measurement', 'verdict': {'rule': 'No worse than ref.', 'instrument': 'cgroup monitor'}, 'depends_on': ['O3']},
            {'id': 'O8', 'form': 'invariant', 'statement': 'Output equivalence.', 'from': {'origin': 'output_level'}, 'observe': 'greedy tokens', 'arms': ['off', 'on', 'reference'], 'level': 'within_ref_spread', 'judged_by': 'comparison', 'verdict': {'withheld': 'U-allowed', 'until_then': 'report', 'rule_once_decided': 'Meets floor.', 'instrument': 'comparator'}, 'depends_on': ['O3']},
        ],
    }
    _dump_yaml(work / 'decision.yaml', dec_opt)
    v1 = _run_cli('verify', '--work-dir', str(work), '--allow-undigested-docs')
    assert v1.returncode != 0
    out1 = v1.stdout + v1.stderr
    assert ('[KIND]' in out1 and 'OPT-ON' in out1) or ('[SOURCE]' in out1 and 'because_quote' in out1), out1

    # 8b. Fix OPT-ON to request quote, keep stays.because_quote as doc-only quote -> must fail SOURCE
    dec_stays = copy.deepcopy(dec_opt)
    dec_stays['obligations'][4]['from'] = {
        'origin': 'kind',
        'item': 'OPT-ON',
        'quote': 'optional startup preloading of top-frequency MoE experts into the GPU expert cache',
    }
    _dump_yaml(work / 'decision.yaml', dec_stays)
    v2 = _run_cli('verify', '--work-dir', str(work), '--allow-undigested-docs')
    assert v2.returncode != 0
    assert '[SOURCE] /scope/parts/0/stays/because_quote' in v2.stdout, v2.stdout


def test_control_09_correct_binding_chunked_and_inline_passes_and_binds_planner(tmp_path: Path) -> None:
    from jiuwenswarm.factory import ai_planner, plan_compile, plan_ir, plan_select, requirements

    work, docs = _grounded_two_doc_work(tmp_path, inline_doc_b=True)
    # Verify ground_core stamped sha256 on inline ground.yaml and source_sha256 on chunks.json
    pkt = yaml.safe_load((work / 'ground.yaml').read_text(encoding='utf-8'))
    inline_b = next(d for d in pkt['user_resources']['documents'] if d['id'] == 'doc-b')
    assert inline_b.get('sha256') == docs['doc-b']['sha256']
    chunk_a = json.loads((work / 'extracted_docs' / 'doc-a.chunks.json').read_text(encoding='utf-8'))
    assert chunk_a.get('source_sha256') == docs['doc-a']['sha256']

    # sha256 omitted in decision.yaml -> assembler stamps it!
    dec = _base_char_decision('doc-prov-test', [
        _doc_ob('O6', 'doc-a', 'C2', DOC_A_UNIQUE_C2_JOINED),
        _doc_ob('O7', 'doc-b', 'C1', DOC_B_UNIQUE_C1),
    ])
    _dump_yaml(work / 'decision.yaml', dec)
    v = _run_cli('verify', '--work-dir', str(work), '--allow-undigested-docs')
    assert v.returncode == 0, v.stdout + v.stderr
    assert '0 findings' in v.stdout, v.stdout

    contract = yaml.safe_load((work / 'contract.yaml').read_text(encoding='utf-8'))
    assert contract['obligations'][5]['from']['doc']['sha256'] == docs['doc-a']['sha256']
    assert contract['obligations'][6]['from']['doc']['sha256'] == docs['doc-b']['sha256']
    sheet_text = (work / 'sheet.txt').read_text(encoding='utf-8')
    assert f'Source: doc=doc-a chunk=C2 sha256={docs["doc-a"]["sha256"][:12]}' in sheet_text
    assert f'Source: doc=doc-b chunk=C1 sha256={docs["doc-b"]["sha256"][:12]}' in sheet_text
    assert str(tmp_path) not in sheet_text

    admitted = ai_planner.admit_contract(contract)
    assert admitted['admitted'] is True, admitted

    cites = requirements.document_citations_info(contract)
    assert {c['doc_id'] for c in cites} == {'doc-a', 'doc-b'}

    # Plan compile must bind contract:doc-a even though 'doc-a' is NOT named in objective or step text.
    plan = {
        'format': plan_ir.FORMAT,
        'steps': [
            {
                'id': 'inspect_base',
                'kind': 'inspect',
                'objective': 'Read baseline runtime constraints and memory layout.',
                'depends_on': [],
                'needs': [],
                'parts': ['memory-planning'],
            },
            {
                'id': 'deliver',
                'kind': 'deliver',
                'objective': 'Deliver baseline characterization report.',
                'depends_on': ['inspect_base'],
            },
        ],
    }
    assert 'doc-a' not in plan['steps'][0]['objective'].lower()
    assert 'doc-a' not in contract['objective']['request'].lower()
    selection = plan_select.context(contract)
    nc_doc, _, _ = plan_compile.compile_plan(plan, selection, contract)
    inspect_node = next(n for n in nc_doc['nodes'] if n['node_id'] == 'inspect_base')
    from_refs = {inp['from'] for inp in inspect_node.get('inputs', [])}
    assert 'contract:doc-a' in from_refs, from_refs
    assert 'contract:doc-b' in from_refs, from_refs


def test_control_10_dirty_prose_passes_and_host_path_fails(tmp_path: Path) -> None:
    from jiuwenswarm.factory import attachments

    work, _ = _grounded_two_doc_work(
        tmp_path,
        doc_a_extra_c1=DIRTY_PROSE_QUOTE,
        doc_a_extra_c2=HOST_PATH_QUOTE,
    )
    # 10a. .cpp / --flag inside from.doc.quote is exempt via verbatim regex -> PASS
    dec_dirty = _base_char_decision('doc-prov-test', [_doc_ob('O6', 'doc-a', 'C1', DIRTY_PROSE_QUOTE)])
    _dump_yaml(work / 'decision.yaml', dec_dirty)
    v_ok = _run_cli('verify', '--work-dir', str(work), '--allow-undigested-docs')
    assert v_ok.returncode == 0, v_ok.stdout + v_ok.stderr

    # 10b. Host path inside from.doc.quote is NEVER exempt -> FAIL FORBIDDEN
    dec_hp = _base_char_decision('doc-prov-test', [_doc_ob('O6', 'doc-a', 'C2', HOST_PATH_QUOTE)])
    _dump_yaml(work / 'decision.yaml', dec_hp)
    v_hp = _run_cli('verify', '--work-dir', str(work), '--allow-undigested-docs')
    assert v_hp.returncode != 0
    assert '[FORBIDDEN]' in v_hp.stdout and 'host path' in v_hp.stdout, v_hp.stdout

    # 10c. Host path in upload note and manifest note -> rejected
    with pytest.raises(ValueError, match='host path'):
        attachments.stage_campaign_attachments(
            tmp_path / 'waves',
            {'docs': [{'filename': 'a.md', 'id': 'spec-a', 'role': 'design_spec', 'content': 'hello world spec\n', 'note': '/home/alice/secret.pdf'}]},
        )
    with pytest.raises(ValueError, match='host path'):
        attachments.validate_manifest([{
            'id': 'spec-a',
            'role': 'design_spec',
            'format': 'md',
            'sha256': 'a' * 64,
            'size_bytes': 16,
            'note': r'C:\Users\alice\secret.pdf',
        }])


# ---------------------------------------------------------------------------
# Control 11: Managed Campaign Attachment Staging -> Forwarding -> Retention
# ---------------------------------------------------------------------------

def _make_cockpit_client(wave_root: Path):
    from jiuwenswarm.factory.gui_wave_executor import WaveExecutor
    from jiuwenswarm.gateway.channel_manager.web.factory_cockpit_http import attach_cockpit_routes

    app = FastAPI()
    executor = WaveExecutor(root=wave_root)
    service = attach_cockpit_routes(app, wave_executor=executor)
    return TestClient(app), service


def test_control_11_upload_manifest_validation_crlf_parity_and_tamper_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jiuwenswarm.factory import attachments, gui_wave_executor
    from jiuwenswarm.factory.store import Store

    if not hasattr(os, 'O_DIRECTORY'):
        monkeypatch.setattr(Store, '_fsync_dir', staticmethod(lambda _p: None))

    wave_root = tmp_path / 'waves'
    client, service = _make_cockpit_client(wave_root)

    # Disable actual POSIX subprocess launch so start_campaign runs in declarative mode while still staging.
    service.continuous_controller._wave_executor.command_for = lambda target: None

    # 11a. Upload real >20 KiB CRLF .md (exceeds legacy 16 KiB /continuous-runs cap)
    md_crlf = (
        f'# Campaign Design Spec\r\n\r\n{DOC_A_UNIQUE_C1}\r\n\r\n'
        + ('Constraint detail line for campaign attachment verification.\r\n' * 420)
    ).encode('utf-8')
    assert len(md_crlf) > 20 * 1024
    expected_md_lf = md_crlf.replace(b'\r\n', b'\n')
    expected_md_sha = _sha256_lf(md_crlf)

    resp_md = client.post(
        '/api/factory/cockpit/attachments',
        json={'docs': [{
            'filename': 'campaign-spec.md',
            'id': 'campaign-spec',
            'role': 'design_spec',
            'content_base64': base64.b64encode(md_crlf).decode('ascii'),
            'note': 'Primary design constraints',
        }]},
    )
    assert resp_md.status_code == 200, resp_md.text
    md_entry = resp_md.json()['attachments'][0]
    assert md_entry['sha256'] == expected_md_sha
    assert md_entry['size_bytes'] == len(expected_md_lf)
    assert md_entry['format'] == 'md'
    assert str(wave_root) not in json.dumps(md_entry)

    # Blob exists, is read-only, and holds canonical LF bytes matching ground_core.sha256_norm
    blob_md = wave_root / '.attachments' / 'sha256' / f'{expected_md_sha}.md'
    assert blob_md.is_file()
    assert not (blob_md.stat().st_mode & stat.S_IWUSR)
    assert blob_md.read_bytes() == expected_md_lf

    # 11b. Upload real >20 KiB pure-Python valid PDF (no pypdf needed for staging/SHA/tamper checks)
    pdf_bytes = _make_minimal_pdf([DOC_A_UNIQUE_C1, DOC_B_UNIQUE_C1], min_bytes=22 * 1024)
    assert len(pdf_bytes) > 20 * 1024
    expected_pdf_sha = _sha256_raw(pdf_bytes)
    resp_pdf = client.post(
        '/api/factory/cockpit/attachments',
        json={'docs': [{
            'filename': 'paper.pdf',
            'id': 'ref-paper',
            'role': 'paper',
            'content_base64': base64.b64encode(pdf_bytes).decode('ascii'),
        }]},
    )
    assert resp_pdf.status_code == 200, resp_pdf.text
    pdf_entry = resp_pdf.json()['attachments'][0]
    assert pdf_entry['sha256'] == expected_pdf_sha
    assert pdf_entry['size_bytes'] == len(pdf_bytes)
    assert pdf_entry['format'] == 'pdf'

    # Reject reserved cuda-op-profile on upload
    resp_res = client.post(
        '/api/factory/cockpit/attachments',
        json={'docs': [{'filename': 'op.md', 'id': 'cuda-op-profile', 'content': 'reserved\n'}]},
    )
    assert resp_res.status_code == 400

    # 11c. POST /continuous-runs accepts upload response manifests directly (M4: zero manual field stripping)
    # and rejects inline content_base64, path, cuda-op-profile, wrong sha256.
    base_camp = {'prompt': 'Optimize decode latency on Bluezone.', 'iterations_k': 1, 'deliveries_per_run': 1}
    assert 'filename' not in md_entry
    assert 'filename' not in pdf_entry
    manifest_md = md_entry
    manifest_pdf = pdf_entry

    bad_payloads = [
        dict(base_camp, attachments=[dict(manifest_md, content_base64='YWJj')]),
        dict(base_camp, attachments=[dict(manifest_md, path=str(blob_md))]),
        dict(base_camp, attachments=[dict(manifest_md, id='cuda-op-profile')]),
        dict(base_camp, attachments=[dict(manifest_md, sha256=('0' if expected_md_sha[0] != '0' else '1') + expected_md_sha[1:])]),
    ]
    for bad in bad_payloads:
        r = client.post('/api/factory/cockpit/continuous-runs', json=bad)
        assert r.status_code == 400, (bad, r.status_code, r.text)

    # 11d. Valid manifest starts campaign with zero prompt pasting & forwards spec['attachments']
    captured_specs: list[dict[str, Any]] = []
    def _capture_runner(campaign, iter_idx, spec):
        captured_specs.append(copy.deepcopy(spec))
        return {'status': 'completed', 'note': 'ok'}
    service.continuous_controller._iteration_runner = _capture_runner

    ok_resp = client.post(
        '/api/factory/cockpit/continuous-runs',
        json=dict(base_camp, attachments=[manifest_md, manifest_pdf]),
    )
    assert ok_resp.status_code == 200, ok_resp.text
    camp = ok_resp.json()
    campaign_id = camp['campaign_id']
    assert DOC_A_UNIQUE_C1 not in camp['prompt']
    assert str(wave_root) not in json.dumps(camp)
    assert len(camp['attachments']) == 2

    # Wait briefly for daemon runner thread to execute _capture_runner
    deadline = time.time() + 5.0
    while not captured_specs and time.time() < deadline:
        time.sleep(0.02)
    assert captured_specs, 'campaign runner did not receive spec'
    assert captured_specs[0]['attachments'] == [manifest_md, manifest_pdf]
    assert DOC_A_UNIQUE_C1 not in captured_specs[0]['prompt']

    # Staged campaign copies match digests 1:1
    resolved = attachments.resolve_campaign_attachment_files(wave_root, campaign_id, [manifest_md, manifest_pdf])
    assert [r['entry']['sha256'] for r in resolved] == [expected_md_sha, expected_pdf_sha]

    # Store artifact persistence via _publish_campaign_attachments
    with Store(tmp_path / 'store-home') as store:
        store.create_task({
            'task_id': 'task-t4',
            'objective': 'Test attachment persistence',
            'constraints': {},
            'allowed_effects': ['workspace.read'],
            'budget': {},
        })
        pub = gui_wave_executor._publish_campaign_attachments(store, 'task-t4', resolved)
        assert [p['artifact_id'] for p in pub] == ['attachment:campaign-spec', 'attachment:ref-paper']
        assert pub[0]['sha256'] == expected_md_sha
        assert pub[1]['sha256'] == expected_pdf_sha
        assert store.artifact_bytes('task-t4', 'attachment:campaign-spec') == expected_md_lf
        assert store.artifact_bytes('task-t4', 'attachment:ref-paper') == pdf_bytes
        obs = store.query('task-t4', kinds=['campaign_attachments'])
        assert any(o.get('kind') == 'campaign_attachments' for o in obs['items'])

    # _verify_contract_attachments fails closed when dropped or mutated
    with pytest.raises(ValueError, match='attachment'):
        gui_wave_executor._verify_contract_attachments({'workspace_resources': {'documents': []}}, [manifest_md])
    with pytest.raises(ValueError, match='attachment'):
        gui_wave_executor._verify_contract_attachments(
            {'workspace_resources': {'documents': [dict(manifest_md, sha256='0' * 64)]}},
            [manifest_md],
        )

    # 11e. Mutating the staged campaign file before worker launch fails closed
    staged_pdf = wave_root / campaign_id / 'attachments' / 'ref-paper.pdf'
    os.chmod(staged_pdf, stat.S_IREAD | stat.S_IWRITE)
    staged_pdf.write_bytes(pdf_bytes + b'X')
    with pytest.raises(ValueError):
        attachments.resolve_campaign_attachment_files(wave_root, campaign_id, [manifest_pdf])


def test_control_11_full_e2e_md_attachment_through_intent_planner_store_handoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real >20 KiB CRLF .md attachment -> upload -> staging -> compile_intent -> admit_contract -> Store -> handoff/result."""
    from jiuwenswarm.factory import (
        ai_planner,
        attachments,
        gui_wave_executor,
        plan_compile,
        plan_ir,
        plan_select,
        requirements,
    )
    from jiuwenswarm.factory.store import Store

    if not hasattr(os, 'O_DIRECTORY'):
        monkeypatch.setattr(Store, '_fsync_dir', staticmethod(lambda _p: None))

    # Generate >20 KiB CRLF markdown doc
    doc_crlf = (
        f'# Bluezone Attachment Spec\r\n\r\n{DOC_A_UNIQUE_C1}\r\n\r\n'
        + ('Detailed attachment specification body line.\r\n' * 500)
    ).encode('utf-8')
    assert len(doc_crlf) > 20 * 1024
    expected_sha = _sha256_lf(doc_crlf)

    wave_root = tmp_path / 'waves'
    staged = attachments.stage_campaign_attachments(
        wave_root,
        {'docs': [{'filename': 'design-spec.md', 'id': 'design-spec', 'role': 'design_spec', 'content_base64': base64.b64encode(doc_crlf).decode('ascii')}]},
    )
    manifest = [{k: staged[0][k] for k in ('id', 'role', 'format', 'sha256', 'size_bytes')}]
    campaign_id = 'crun-abcdef012345'
    attachments.materialize_campaign_attachments(wave_root, campaign_id, manifest)
    resolved = attachments.resolve_campaign_attachment_files(wave_root, campaign_id, manifest)

    # Run real ground -> verify CLI (zero prompt pasting)
    work_dir = tmp_path / 'ground-work'
    g = _run_cli(
        'ground', '--target', MUSE_TARGET, '--id', 'wave-att-e2e',
        '--text', BASE_REQUEST_TEXT,
        '--doc', f'design-spec:design_spec={resolved[0]["path"]}',
        '--out-dir', str(work_dir),
    )
    assert g.returncode == 0, g.stdout + g.stderr

    req_json = json.loads((work_dir / 'request.json').read_text(encoding='utf-8'))
    assert DOC_A_UNIQUE_C1 not in req_json['description']
    req_doc = next(d for d in req_json['workspace_resources']['documents'] if d['id'] == 'design-spec')
    assert req_doc['sha256'] == expected_sha

    chunk_payload = json.loads((work_dir / 'extracted_docs' / 'design-spec.chunks.json').read_text(encoding='utf-8'))
    assert chunk_payload['source_sha256'] == expected_sha

    dec = _base_char_decision('wave-att-e2e', [_doc_ob('O6', 'design-spec', 'C1', DOC_A_UNIQUE_C1)])
    _dump_yaml(work_dir / 'decision.yaml', dec)
    v = _run_cli('verify', '--work-dir', str(work_dir), '--allow-undigested-docs')
    assert v.returncode == 0, v.stdout + v.stderr

    contract = requirements.load(work_dir / 'contract.yaml')
    gui_wave_executor._verify_contract_attachments(contract, manifest)
    admitted = ai_planner.admit_contract(contract, raw_contract_yaml=(work_dir / 'contract.yaml').read_bytes())
    assert admitted['admitted'] is True, admitted

    cites = requirements.document_citations_info(contract)
    assert len(cites) == 1 and cites[0]['doc_id'] == 'design-spec' and cites[0]['sha256'] == expected_sha

    # Also verify plan_compile binds contract:design-spec even though unnamed in prompt
    plan = {
        'format': plan_ir.FORMAT,
        'steps': [
            {'id': 'inspect_base', 'kind': 'inspect', 'objective': 'Check baseline constraints.', 'depends_on': [], 'needs': [], 'parts': ['memory-planning']},
            {'id': 'deliver', 'kind': 'deliver', 'objective': 'Deliver baseline report.', 'depends_on': ['inspect_base']},
        ],
    }
    selection = plan_select.context(contract)
    nc_doc, _, _ = plan_compile.compile_plan(plan, selection, contract)
    inspect_node = next(n for n in nc_doc['nodes'] if n['node_id'] == 'inspect_base')
    assert 'contract:design-spec' in {i['from'] for i in inspect_node.get('inputs', [])}

    # Verify artifact publication into Store matches exact SHA-256
    with Store(tmp_path / 'campaign-store') as store:
        store.create_task({
            'task_id': 'task-e2e',
            'objective': 'e2e attachment retention',
            'constraints': {},
            'allowed_effects': ['workspace.read'],
            'budget': {},
        })
        pub = gui_wave_executor._publish_campaign_attachments(store, 'task-e2e', resolved)
        assert pub[0]['sha256'] == expected_sha
        assert pub[0]['artifact_id'] == 'attachment:design-spec'
        assert hashlib.sha256(store.artifact_bytes('task-e2e', 'attachment:design-spec')).hexdigest() == expected_sha


def test_control_11_execute_wave_forwards_attachments_and_retains_handoff_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise gui_wave_executor.execute_wave() attachment forwarding, Store persistence, handoff & result."""
    import shutil
    import types
    from jiuwenswarm.factory import (
        ai_planner,
        attachments,
        gui_wave_executor,
        intent_compiler,
        requirements,
        reviewer_preflight,
        scheduler_handoff,
        tla_check,
    )
    import jiuwenswarm.factory.agent_runtime as agent_runtime
    from jiuwenswarm.factory.store import Store

    if not hasattr(os, 'O_DIRECTORY'):
        monkeypatch.setattr(Store, '_fsync_dir', staticmethod(lambda _p: None))

    # Stub only POSIX-only fcntl modules + external Lab GPU dispatch on Windows.
    captured: dict[str, Any] = {}
    fake_dispatch = types.ModuleType('jiuwenswarm.factory.bluezone_wave_dispatch')
    fake_dispatch.WaveMeasurementError = type('WaveMeasurementError', (RuntimeError,), {})
    fake_dispatch.preflight = lambda *_a, **_kw: None

    def _fake_dispatch_wave(directory, inputs, gpus, deliveries, handoff, **_kw):
        captured['handoff'] = copy.deepcopy(handoff)
        winner_id = deliveries[0]['id']
        (directory / 'wave-handoff.json').write_text(json.dumps(handoff, indent=2), encoding='utf-8')
        board = {'results': [{'id': winner_id, 'role': 'candidate', 'parity': True, 'decode_tok_s': 42.0}]}
        contenders = [{'id': winner_id, 'task_id': 'task-ew', 'runtime': {'switches': {}}, 'source': deliveries[0]['source']}]
        receipt = {
            'job_id': 'job-ew',
            'task_id': 'wave-task-ew',
            'wave_task_id': 'wave-task-ew',
            'wave_id': directory.name,
            'package_id': 'pkg-1',
            'request_id': 'req-ew',
            'evidence_id': 'req-ew:report',
            'manager_report_sha256': 'e' * 64,
            'report_sha256': 'f' * 64,
            'outcome': 'completed',
            'attempt_id': handoff.get('attempt_id'),
            'scheduler_task_ids': [b['task_id'] for b in handoff.get('pipeline', ()) if b.get('task_id')],
            'scheduler_task_links': [
                {
                    'wave_task_id': 'wave-task-ew',
                    'wave_id': directory.name,
                    'scheduler_task_id': b['task_id'],
                    'scheduler_run_id': b.get('run_id'),
                    'batch_id': b.get('batch_id'),
                    'attempt_id': handoff.get('attempt_id'),
                    'plan_id': b.get('plan_id'),
                    'intent_id': b.get('intent_id'),
                    'wave_contract_sha256': b.get('wave_contract_sha256'),
                    'scheduler_contract_sha256': b.get('scheduler_contract_sha256'),
                    'contract_sha256': b.get('scheduler_contract_sha256'),
                }
                for b in handoff.get('pipeline', ())
                if b.get('task_id')
            ],
        }
        return handoff, board, contenders, receipt

    fake_dispatch.dispatch_wave = _fake_dispatch_wave
    monkeypatch.setitem(sys.modules, 'jiuwenswarm.factory.bluezone_wave_dispatch', fake_dispatch)
    import jiuwenswarm.factory as factory_pkg
    monkeypatch.setattr(factory_pkg, 'bluezone_wave_dispatch', fake_dispatch, raising=False)

    class _FakeController:
        def __init__(self, home, grants=None):
            self.store = Store(home)

        async def run(self, task_id):
            return {'outcome': 'delivered'}

    fake_ctrl_mod = types.ModuleType('jiuwenswarm.factory.controller')
    fake_ctrl_mod.Controller = _FakeController
    monkeypatch.setitem(sys.modules, 'jiuwenswarm.factory.controller', fake_ctrl_mod)

    wave_root = tmp_path / 'waves'
    campaign_id = 'crun-deadbeef0001'
    wave_dir = wave_root / f'gui-wave-{campaign_id}-iter1'
    wave_dir.mkdir(parents=True)

    doc_crlf = (
        f'# Bluezone Attachment Spec\r\n\r\n{DOC_A_UNIQUE_C1}\r\n\r\n'
        + ('Detailed attachment specification body line.\r\n' * 500)
    ).encode('utf-8')
    expected_sha = _sha256_lf(doc_crlf)
    staged = attachments.stage_campaign_attachments(
        wave_root,
        {'docs': [{'filename': 'design-spec.md', 'id': 'design-spec', 'role': 'design_spec', 'content_base64': base64.b64encode(doc_crlf).decode('ascii')}]},
    )
    manifest = [{k: staged[0][k] for k in ('id', 'role', 'format', 'sha256', 'size_bytes')}]
    attachments.materialize_campaign_attachments(wave_root, campaign_id, manifest)

    # Minimal Bluezone host fixtures
    model_file = tmp_path / 'granite.gguf'
    model_file.write_bytes(b'x' * 1024)
    profile_file = tmp_path / 'op_profile.json'
    profile_file.write_text(
        json.dumps({'top_ops': [{'op': 'MUL_MAT', 'shape': [256, 256], 'gpu_us_per_token': 12.5}]}) + '\n',
        encoding='utf-8',
    )
    stock_file = tmp_path / 'llama-server'
    stock_file.write_bytes(b'bin')
    cuda_bin = tmp_path / 'cuda' / 'bin'
    cuda_bin.mkdir(parents=True)
    (cuda_bin / 'nvcc').write_bytes(b'nvcc')

    from contextlib import nullcontext
    monkeypatch.setattr(agent_runtime, 'runtime_problems', lambda *_a, **_kw: [])
    monkeypatch.setattr(tla_check, 'preflight', lambda *_a, **_kw: None)
    monkeypatch.setattr(reviewer_preflight, 'preflight', lambda *_a, **_kw: None)
    monkeypatch.setattr(gui_wave_executor, '_gpu_ids', lambda: {'GPU-00000000-0000-0000-0000-000000000001': '0', 'GPU-00000000-0000-0000-0000-000000000002': '1'})
    monkeypatch.setattr(gui_wave_executor, 'gpu_locks', lambda _g: nullcontext())
    monkeypatch.setattr(gui_wave_executor, 'check_isolation', lambda: None)
    monkeypatch.setattr(gui_wave_executor, '_source_revision', lambda *_a, **_kw: 'a' * 40)
    monkeypatch.setattr(gui_wave_executor, '_inputs', lambda *_a, **_kw: {'model': model_file, 'profile': profile_file, 'stock': stock_file, 'cuda': tmp_path / 'cuda'})
    monkeypatch.setattr(gui_wave_executor, 'staged_quant', lambda *_a, **_kw: 'Q4_K_M', raising=False)
    import jiuwenswarm.factory.gui_wave_lab as gwl
    monkeypatch.setattr(gwl, 'staged_quant', lambda *_a, **_kw: 'Q4_K_M')
    monkeypatch.setattr(gui_wave_executor, 'resolve_campaign_model_routing', lambda **_kw: {'provider': 'test'})
    monkeypatch.setattr(gui_wave_executor, '_publish_cuda_profile', lambda *_a, **_kw: None)
    monkeypatch.setattr(gui_wave_executor, '_retain_winner_source', lambda *_a, **_kw: 'b' * 40)
    monkeypatch.setattr(gui_wave_executor, '_ensure_wave_cdr_report', lambda *_a, **_kw: None)
    monkeypatch.setattr(gui_wave_executor, '_update_cc_scorecard', lambda *_a, **_kw: None)
    monkeypatch.setattr(gui_wave_executor, '_record_lane_offers', lambda *_a, **_kw: None)
    monkeypatch.setattr(gui_wave_executor, '_lane_offer_history', lambda *_a, **_kw: [])
    monkeypatch.setattr(gui_wave_executor, '_wave_receipt_history', lambda *_a, **_kw: [])
    monkeypatch.setattr(gui_wave_executor, '_ranked', lambda _h, b: b['results'])
    monkeypatch.setattr(gui_wave_executor, '_delivery_sources', lambda *_a, **_kw: [{
        'node_id': 'deliver_1',
        'package_id': 'pkg-1',
        'bundle_sha256': 'c' * 64,
        'runtime': {'switches': {}},
        'arm': 'cand-1',
        'source': {'base_commit': 'a' * 40, 'head_tree': 'd' * 40},
    }])
    monkeypatch.setattr(requirements, 'target_info', lambda _c: {'profile': 'bluezone-sm89'})
    monkeypatch.setattr(requirements, 'engine_info', lambda _c: {'revision': 'a' * 40, 'repository': 'https://example.invalid/repo.git'})

    async def _fake_compile_intent(grounding, intent_dir, **kwargs):
        captured['docs'] = kwargs.get('docs')
        captured['goal'] = grounding['intent']['goal']
        intent_dir.mkdir(parents=True, exist_ok=True)
        # Emit minimal contract containing both cuda-op-profile and design-spec + citation
        contract_doc = {
            'schema': 'intent.contract/2',
            'contract': {'id': 'ew-att', 'version': 1, 'state': 'accepted'},
            'objective': {'kind': 'improve', 'request': grounding['intent']['goal']},
            'subject': {
                'engine': {'name': 'llama-cpp', 'revision': 'a' * 40},
                'model': {'name': 'granite'},
                'machine': {'name': 'bluezone-sm89'},
            },
            'workspace_resources': {
                'documents': [
                    {'id': 'cuda-op-profile', 'role': 'benchmark_spec', 'format': 'md', 'sha256': 'e' * 64, 'size_bytes': 64},
                    dict(manifest[0]),
                ],
            },
            'obligations': [
                {
                    'id': 'O1',
                    'form': 'report',
                    'statement': 'Cite attached design spec.',
                    'from': {'origin': 'document', 'doc': {'doc_id': 'design-spec', 'sha256': expected_sha, 'chunk_id': 'C1', 'quote': DOC_A_UNIQUE_C1}},
                },
            ],
            'measurement': {'arms': [{'id': 'cand-1'}], 'observed': {}},
        }
        _dump_yaml(intent_dir / 'contract.yaml', contract_doc)
        return {'state': 'succeeded'}

    async def _fake_synthesize(contract, plan_dir, **_kw):
        plan_dir.mkdir(parents=True, exist_ok=True)
        (plan_dir / 'graph.json').write_text(json.dumps({'nodes': []}), encoding='utf-8')
        return {'state': 'succeeded'}

    def _fake_ingest(graph_path, home, **_kw):
        captured['store_home'] = home
        with Store(home) as store:
            store.create_task({
                'task_id': 'task-ew',
                'objective': 'ew',
                'constraints': {},
                'allowed_effects': ['workspace.read'],
                'budget': {},
                'source': {'pre_integration_commit': 'a' * 40},
            })
        return {'task_id': 'task-ew', 'run_id': 'run-ew'}

    # Force a target spec with one MiB gpu_vram memory_budget so execute_wave passes budget check
    target_yaml = tmp_path / 'bluezone-sm89.target.yaml'
    _dump_yaml(target_yaml, {
        'id': 'bluezone-sm89',
        'kind': 'engine_spec',
        'spec_level': 'target',
        'contract': {'requirements': [{'id': 'c-mem', 'quantity': 'memory_budget', 'unit': 'MiB', 'pool': 'gpu_vram', 'value': 16000}]},
    })
    monkeypatch.setattr(gui_wave_executor, 'resolve_target_spec', lambda *_a, **_kw: target_yaml)
    monkeypatch.setattr(intent_compiler, 'compile_intent', _fake_compile_intent)
    monkeypatch.setattr(ai_planner, 'synthesize', _fake_synthesize)
    monkeypatch.setattr(scheduler_handoff, 'ingest_graph_for_scheduler', _fake_ingest)
    import jiuwenswarm.factory.profile_gaps as profile_gaps
    monkeypatch.setattr(profile_gaps, 'offer_releases', lambda *_a, **_kw: None)
    monkeypatch.setattr(profile_gaps, 'route_campaign_profiles', lambda *_a, **_kw: None)
    # Bypass ontology copytree when target is outside bundled specs
    monkeypatch.setattr(intent_compiler, 'ontology_root', lambda *_a, **_kw: tmp_path / 'onto-fake')
    fake_onto = tmp_path / 'onto-fake' / 'examples' / 'specs'
    fake_onto.mkdir(parents=True)
    shutil.copyfile(target_yaml, fake_onto / 'bluezone-sm89.target.yaml')

    spec = {
        'campaign_id': campaign_id,
        'target_profile': 'bluezone-sm89',
        'prompt': 'Optimize decode latency on Bluezone.',
        'dimension_shape': '1x1x1',
        'deliveries_per_run': 1,
        'attachments': manifest,
    }
    result = asyncio.run(gui_wave_executor.execute_wave(spec, wave_dir))

    assert any(d['id'] == 'design-spec' for d in captured['docs'])
    assert DOC_A_UNIQUE_C1 not in captured['goal']
    assert captured['handoff']['attachments'][0]['sha256'] == expected_sha
    assert captured['handoff']['attachments'][0]['artifact_id'] == 'attachment:design-spec'
    assert captured['handoff']['doc_citations'][0]['doc_id'] == 'design-spec'
    assert captured['handoff']['doc_citations'][0]['sha256'] == expected_sha
    assert result['attachments'][0]['sha256'] == expected_sha
    assert result['doc_citations'][0]['doc_id'] == 'design-spec'
    assert str(wave_root) not in json.dumps(captured['handoff'])
    assert str(wave_root) not in json.dumps(result)
    assert DOC_A_UNIQUE_C1 not in json.dumps(result)

    with Store(captured['store_home']) as store:
        assert hashlib.sha256(store.artifact_bytes('task-ew', 'attachment:design-spec')).hexdigest() == expected_sha

    # Mutate staged file before worker launch -> execute_wave fails closed immediately
    staged_md = wave_root / campaign_id / 'attachments' / 'design-spec.md'
    os.chmod(staged_md, stat.S_IREAD | stat.S_IWRITE)
    staged_md.write_bytes(staged_md.read_bytes() + b'TAMPER')
    with pytest.raises(ValueError):
        asyncio.run(gui_wave_executor.execute_wave(spec, wave_dir))


def test_control_11_pdf_full_extraction_requires_pypdf(tmp_path: Path) -> None:
    """Deferred to Bluezone Linux .venv when pypdf is absent on Windows."""
    pytest.importorskip('pypdf')
    from jiuwenswarm.factory import ai_planner, attachments, gui_wave_executor, requirements

    pdf_bytes = _make_minimal_pdf([f'Page 1\n{DOC_A_UNIQUE_C1}', f'Page 2\n{DOC_A_UNIQUE_C2}'], min_bytes=22 * 1024)
    expected_sha = _sha256_raw(pdf_bytes)
    wave_root = tmp_path / 'waves'
    staged = attachments.stage_campaign_attachments(
        wave_root,
        {'docs': [{'filename': 'spec.pdf', 'id': 'pdf-spec', 'role': 'paper', 'content_base64': base64.b64encode(pdf_bytes).decode('ascii')}]},
    )
    manifest = [{k: staged[0][k] for k in ('id', 'role', 'format', 'sha256', 'size_bytes')}]
    attachments.materialize_campaign_attachments(wave_root, 'crun-111122223333', manifest)
    resolved = attachments.resolve_campaign_attachment_files(wave_root, 'crun-111122223333', manifest)

    work = tmp_path / 'pdf-work'
    g = _run_cli(
        'ground', '--target', MUSE_TARGET, '--id', 'pdf-e2e',
        '--text', BASE_REQUEST_TEXT,
        '--doc', f'pdf-spec:paper={resolved[0]["path"]}',
        '--out-dir', str(work),
    )
    assert g.returncode == 0, g.stdout + g.stderr
    req_json = json.loads((work / 'request.json').read_text(encoding='utf-8'))
    assert DOC_A_UNIQUE_C1 not in req_json['description']
    assert req_json['workspace_resources']['documents'][0]['sha256'] == expected_sha

    dec = _base_char_decision('pdf-e2e', [_doc_ob('O6', 'pdf-spec', 'C1', DOC_A_UNIQUE_C1)])
    _dump_yaml(work / 'decision.yaml', dec)
    v = _run_cli('verify', '--work-dir', str(work), '--allow-undigested-docs')
    assert v.returncode == 0, v.stdout + v.stderr
    contract = requirements.load(work / 'contract.yaml')
    gui_wave_executor._verify_contract_attachments(contract, manifest)
    assert ai_planner.admit_contract(contract)['admitted'] is True


# ---------------------------------------------------------------------------
# Wave 3.5 (T8) negative controls: H7, H8, M3, M4, M6
# ---------------------------------------------------------------------------

def test_h7_matching_substitution_and_inline_tamper_fail(tmp_path: Path) -> None:
    work, contract, docs = _make_base_contract_with_doc_citation(tmp_path)
    chunk_file = work / 'extracted_docs' / 'doc-a.chunks.json'
    payload = json.loads(chunk_file.read_text(encoding='utf-8'))

    # Replace BOTH chunk text AND quote in contract while preserving source_sha256!
    fake_quote = 'Fabricated replacement quote anchored only in tampered chunk.'
    orig_sha = payload['source_sha256']
    assert orig_sha == docs['doc-a']['sha256']
    for ch in payload['chunks']:
        if ch.get('chunk_id') == 'C2':
            ch['text'] = fake_quote
            ch['char_range'] = [0, len(fake_quote)]
    chunk_file.write_text(json.dumps(payload, indent=1), encoding='utf-8')
    tampered_contract = copy.deepcopy(contract)
    tampered_contract['obligations'][5]['from']['doc']['quote'] = fake_quote
    tampered_path = work / 'contract-matching-sub.yaml'
    _dump_yaml(tampered_path, tampered_contract)

    chk = _run_check_core(
        '--request', str(work / 'request.json'),
        '--contract', str(tampered_path),
        '--ontology', str(ONTOLOGY),
        '--work-dir', str(work),
        '--quiet',
    )
    assert chk.returncode != 0, 'matching substitution (chunks.json text + quote) must fail closed'
    assert '[SOURCE] /obligations/5/from/doc/' in chk.stdout, chk.stdout

    # Also test inline ground.yaml matching substitution while preserving sha256.
    ground_path = work / 'ground.yaml'
    ground_doc = yaml.safe_load(ground_path.read_text(encoding='utf-8'))
    for d in ground_doc['user_resources']['documents']:
        if d.get('id') == 'doc-b':
            d['text'] = fake_quote
    _dump_yaml(ground_path, ground_doc)
    inline_contract = copy.deepcopy(contract)
    inline_contract['obligations'][5]['from']['doc'] = {
        'doc_id': 'doc-b',
        'sha256': docs['doc-b']['sha256'],
        'chunk_id': 'C1',
        'quote': fake_quote,
    }
    inline_path = work / 'contract-inline-sub.yaml'
    _dump_yaml(inline_path, inline_contract)
    chk_inline = _run_check_core(
        '--request', str(work / 'request.json'),
        '--contract', str(inline_path),
        '--ontology', str(ONTOLOGY),
        '--work-dir', str(work),
        '--quiet',
    )
    assert chk_inline.returncode != 0, 'inline ground.yaml matching substitution must fail closed'
    assert '[SOURCE] /obligations/5/from/doc/' in chk_inline.stdout, chk_inline.stdout


def test_h7_duplicate_chunk_ids_rejected(tmp_path: Path) -> None:
    work, _, _ = _make_base_contract_with_doc_citation(tmp_path)
    chunk_file = work / 'extracted_docs' / 'doc-a.chunks.json'
    payload = json.loads(chunk_file.read_text(encoding='utf-8'))
    dup = copy.deepcopy(payload['chunks'][-1])
    dup['text'] = 'Duplicate chunk shadowing earlier entry.'
    payload['chunks'].append(dup)
    chunk_file.write_text(json.dumps(payload, indent=1), encoding='utf-8')

    chk = _run_check_core(
        '--request', str(work / 'request.json'),
        '--contract', str(work / 'contract.yaml'),
        '--ontology', str(ONTOLOGY),
        '--work-dir', str(work),
        '--quiet',
    )
    assert chk.returncode != 0, 'duplicate chunk_id must fail closed'
    assert 'duplicate chunk_id' in chk.stdout.lower(), chk.stdout


def test_h7_dewrap_preserves_lexical_hyphens() -> None:
    sys.path.insert(0, str(REPO / 'system-ontology' / 'compiler' / 'scripts'))
    import grounding_checks

    assert grounding_checks.quote_anchored_in_text('data compression saves VRAM', 'data compres-\nsion saves VRAM') is True
    assert grounding_checks.quote_anchored_in_text('data compression saves VRAM', 'data compres-\r\nsion saves VRAM') is True
    assert grounding_checks.quote_anchored_in_text('strict nonregression required', 'strict non-regression required') is False
    assert grounding_checks.quote_anchored_in_text('must use readonly mount', 'must use read-only mount') is False
    assert grounding_checks.quote_anchored_in_text('uses f16kv cache layout', 'uses f16-kv cache layout') is False
    assert grounding_checks.dewrap_hyphenated('non-regression f16-kv read-only') == 'non-regression f16-kv read-only'


def test_h8_materialize_creates_private_immutable_copy_no_hardlink(tmp_path: Path) -> None:
    from jiuwenswarm.factory import attachments

    wave_root = tmp_path / 'waves'
    content = (f'# Private Spec\n{DOC_A_UNIQUE_C1}\n' * 80).encode('utf-8')
    staged = attachments.stage_campaign_attachments(
        wave_root,
        {'docs': [{'filename': 'spec.md', 'id': 'spec-a', 'role': 'design_spec', 'content': content.decode('utf-8')}]},
    )
    manifest = list(staged)
    assert 'filename' not in manifest[0]
    campaign_id = 'crun-123456abcdef'
    attachments.materialize_campaign_attachments(wave_root, campaign_id, manifest)
    blob_path = wave_root / '.attachments' / 'sha256' / f'{manifest[0]["sha256"]}.md'
    dest_path = wave_root / campaign_id / 'attachments' / 'spec-a.md'

    blob_st = blob_path.stat()
    dest_st = dest_path.stat()
    assert dest_st.st_ino != blob_st.st_ino, 'campaign attachment must not share mutable inode with blob store'
    assert dest_st.st_nlink == 1, 'campaign attachment must have private inode (nlink == 1)'
    assert not (dest_st.st_mode & stat.S_IWUSR), 'campaign attachment must be read-only'

    # Real hard-link negative control: resolve_campaign_attachment_files rejects shared inode (nlink > 1)
    alias_path = tmp_path / 'external-alias.md'
    os.link(dest_path, alias_path)
    with pytest.raises(ValueError, match='hard|link|inode|private'):
        attachments.resolve_campaign_attachment_files(wave_root, campaign_id, manifest)


def test_h8_compile_intent_excludes_raw_doc_excerpts_from_persisted_prompt(tmp_path: Path) -> None:
    from jiuwenswarm.factory import intent_compiler

    sentinel = 'UNIQUE_SENTINEL_EXCERPT_DO_NOT_PASTE_918273645'
    doc_path = tmp_path / 'spec.md'
    doc_text = f'# Policy Spec\n\n{sentinel}\n\n' + ('Reference specification body line.\n' * 160)
    doc_path.write_text(doc_text, encoding='utf-8', newline='\n')
    run_dir = tmp_path / 'intent-run'
    prompts_seen: list[str] = []

    async def _invoke(prompt: str, system: str) -> dict[str, Any]:
        prompts_seen.append(prompt)
        if len(prompts_seen) == 1:
            return {'text': json.dumps({'read_doc': {'doc_id': 'doc-a', 'chunk': 'C1'}})}
        meta = json.loads((run_dir / 'meta.json').read_text(encoding='utf-8'))
        dec = _base_char_decision(meta['request_id'])
        return {'text': yaml.safe_dump(dec, sort_keys=False)}

    status = asyncio.run(
        intent_compiler.compile_intent(
            BASE_REQUEST_TEXT,
            run_dir,
            target=MUSE_TARGET,
            docs=[{'id': 'doc-a', 'role': 'design_spec', 'path': str(doc_path)}],
            invoke=_invoke,
            rounds=1,
        )
    )
    req_json = json.loads((run_dir / 'request.json').read_text(encoding='utf-8'))
    assert sentinel not in req_json['description']
    prompt_0 = (run_dir / 'rounds' / '1' / 'prompt.txt').read_text(encoding='utf-8')
    assert sentinel not in prompt_0, 'raw doc excerpt must not be auto-injected into initial persisted prompt'
    assert 'doc-a' in prompt_0
    # After explicit read_doc tool call, the next turn receives the chunk content.
    prompt_1 = (run_dir / 'rounds' / '1' / 'prompt-1.txt').read_text(encoding='utf-8')
    assert sentinel in prompt_1, 'explicit read_doc must still return document content'
    assert status['state'] in {'succeeded', 'failed'}


def test_h8_compile_intent_excludes_pdf_prose_from_prompt(tmp_path: Path) -> None:
    """Deferred to Bluezone Linux .venv when pypdf is absent on Windows."""
    pytest.importorskip('pypdf')
    from jiuwenswarm.factory import intent_compiler

    sentinel = 'PDF_SENTINEL_PROSE_NEVER_IN_PROMPT_445566'
    pdf_bytes = _make_minimal_pdf([f'Page 1\n{sentinel}', f'Page 2\n{DOC_A_UNIQUE_C2}'], min_bytes=22 * 1024)
    pdf_path = tmp_path / 'paper.pdf'
    pdf_path.write_bytes(pdf_bytes)
    run_dir = tmp_path / 'intent-pdf-run'

    async def _invoke(prompt: str, system: str) -> dict[str, Any]:
        return {'text': 'invalid'}

    asyncio.run(
        intent_compiler.compile_intent(
            BASE_REQUEST_TEXT,
            run_dir,
            target=MUSE_TARGET,
            docs=[{'id': 'pdf-spec', 'role': 'paper', 'path': str(pdf_path)}],
            invoke=_invoke,
            rounds=1,
        )
    )
    req_json = json.loads((run_dir / 'request.json').read_text(encoding='utf-8'))
    assert sentinel not in req_json['description']
    prompt_0 = (run_dir / 'rounds' / '1' / 'prompt.txt').read_text(encoding='utf-8')
    assert sentinel not in prompt_0
    assert 'pdf-spec' in prompt_0


def test_m3_check_numeric_bound_hyphenated_units_and_bare_numbers() -> None:
    sys.path.insert(0, str(REPO / 'system-ontology' / 'compiler' / 'scripts'))
    import check_core

    quantities = {'memory_budget': {'dimension': 'bytes'}}
    rmeta = {'quantity': 'memory_budget', 'value': 16, 'unit': 'GiB'}

    def _run_case(against: str) -> list[tuple[str, str, str]]:
        findings: list[tuple[str, str, str]] = []
        ob = {'bound': {'relation': 'at_most', 'basis': 'absolute', 'against': against}, 'verdict': {}}
        check_core._check_numeric_bound(ob, '/obligations/0', 'c-mem', rmeta, quantities, lambda t, p, m: findings.append((t, p, m)))
        return findings

    bad_ms = _run_case('500-ms')
    assert bad_ms and bad_ms[0][0] == 'SOURCE' and 'ms' in bad_ms[0][2], bad_ms
    bad_cmp_ms = _run_case('<= 500-ms')
    assert bad_cmp_ms and bad_cmp_ms[0][0] == 'SOURCE' and 'ms' in bad_cmp_ms[0][2], bad_cmp_ms
    bad_cmp_ctx = _run_case('<= 4096-token budget')
    assert bad_cmp_ctx and bad_cmp_ctx[0][0] == 'SOURCE' and 'token' in bad_cmp_ctx[0][2], bad_cmp_ctx
    bad_bare_ctx = _run_case('32 per 100-ms')
    assert bad_bare_ctx and bad_bare_ctx[0][0] == 'SOURCE', bad_bare_ctx
    bad_hyphen_gib = _run_case('32-GiB')
    assert bad_hyphen_gib and bad_hyphen_gib[0][0] == 'SOURCE', bad_hyphen_gib
    assert _run_case('4096-token budget') == []
    assert _run_case('12 per 100-ms') == []
    assert _run_case('8 GiB on 500-ms decode') == []
    assert _run_case('16-bit') == []


def test_m6_upload_count_and_streaming_body_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from jiuwenswarm.factory import attachments
    from jiuwenswarm.gateway.channel_manager.web import factory_cockpit_http

    # 1. Too many docs rejected BEFORE base64 decoding any item.
    decode_calls = 0
    real_b64decode = base64.b64decode

    def _spy_b64decode(*args, **kwargs):
        nonlocal decode_calls
        decode_calls += 1
        return real_b64decode(*args, **kwargs)

    monkeypatch.setattr(attachments.base64, 'b64decode', _spy_b64decode)
    too_many = {
        'docs': [
            {'filename': f'd{i}.md', 'id': f'doc-{i}', 'role': 'reference', 'content_base64': base64.b64encode(b'hello').decode()}
            for i in range(attachments.MAX_MANIFEST_ENTRIES + 1)
        ]
    }
    with pytest.raises(ValueError, match='Too many attachments'):
        attachments.stage_campaign_attachments(tmp_path / 'waves', too_many)
    assert decode_calls == 0, 'base64 decoding ran before attachment count limit check'

    # 2. Aggregate pre-decode cap rejects before decoding the item that pushes past TOTAL_LIMIT.
    decode_calls = 0
    nine_mb_b64 = base64.b64encode(b'a' * (9 * 1024 * 1024)).decode('ascii')
    over_agg = {
        'docs': [
            {'filename': f'big-{i}.md', 'id': f'big-{i}', 'role': 'reference', 'content_base64': nine_mb_b64}
            for i in range(3)
        ]
    }
    with pytest.raises(ValueError, match='size limit|25 MiB'):
        attachments.parse_uploads(over_agg, groups=('docs',), max_count=attachments.MAX_MANIFEST_ENTRIES)
    assert decode_calls < 3, 'third oversized base64 doc should fail pre-decode aggregate check'

    # 3. Streaming limit rejects oversized upload WITHOUT buffering entire body or honoring huge multipart.
    monkeypatch.setattr(factory_cockpit_http, 'ATTACHMENTS_MAX_BYTES', 1024)
    wave_root = tmp_path / 'stream-waves'
    from jiuwenswarm.factory.gui_wave_executor import WaveExecutor
    app = FastAPI()
    factory_cockpit_http.attach_cockpit_routes(app, wave_executor=WaveExecutor(root=wave_root))

    bytes_emitted = 0

    async def _run_streaming_check(headers: list[tuple[bytes, bytes]], total_chunks: int, chunk_size: int) -> int:
        nonlocal bytes_emitted
        bytes_emitted = 0
        sent = 0
        responses: list[dict[str, Any]] = []

        async def _receive() -> dict[str, Any]:
            nonlocal sent, bytes_emitted
            if sent >= total_chunks:
                return {'type': 'http.request', 'body': b'', 'more_body': False}
            sent += 1
            bytes_emitted += chunk_size
            return {'type': 'http.request', 'body': b'x' * chunk_size, 'more_body': sent < total_chunks}

        async def _send(msg: dict[str, Any]) -> None:
            responses.append(msg)

        scope = {
            'type': 'http',
            'asgi': {'version': '3.0'},
            'http_version': '1.1',
            'method': 'POST',
            'scheme': 'http',
            'path': '/api/factory/cockpit/attachments',
            'raw_path': b'/api/factory/cockpit/attachments',
            'query_string': b'',
            'headers': headers,
            'server': ('testserver', 80),
        }
        await app(scope, _receive, _send)
        start = next(r for r in responses if r['type'] == 'http.response.start')
        return int(start['status'])

    # Chunked/no Content-Length stream stops reading immediately after crossing 1024-byte cap.
    status_stream = asyncio.run(_run_streaming_check(
        [(b'host', b'testserver'), (b'origin', b'http://testserver'), (b'content-type', b'application/json')],
        total_chunks=20,
        chunk_size=512,
    ))
    assert status_stream == 413
    assert bytes_emitted <= 2048, f'expected bounded streaming abort, read {bytes_emitted} bytes'

    # Multipart request rejected with 415 without reading body.
    status_mp = asyncio.run(_run_streaming_check(
        [(b'host', b'testserver'), (b'origin', b'http://testserver'), (b'content-type', b'multipart/form-data; boundary=abc')],
        total_chunks=5,
        chunk_size=512,
    ))
    assert status_mp == 415
    assert bytes_emitted == 0, f'multipart body should not be read, emitted {bytes_emitted} bytes'
