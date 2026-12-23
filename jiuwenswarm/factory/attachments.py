"""Shared upload validation, canonicalization, and immutable staging for Factory attachments.

Single owner reused by both ``factory_intent_http.py`` and managed Bluezone campaigns
(``factory_cockpit_http.py`` / ``cockpit_adapters.py`` / ``gui_wave_executor.py``).

Canonical digest parity with ``system-ontology/compiler/scripts/ground_core.py``:
- ``.pdf``: raw bytes SHA-256 (stored verbatim).
- ``.md`` / ``.txt``: strict UTF-8 with CRLF normalized to LF (``\\r\\n -> \\n``) SHA-256.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PureWindowsPath
import re
import stat
from typing import Any

from jiuwenswarm.factory import intent_compiler

FILE_LIMIT = 10 * 1024 * 1024
TOTAL_LIMIT = 25 * 1024 * 1024
MAX_MANIFEST_ENTRIES = 16
UPLOAD_TYPES: dict[str, tuple[str, set[str]]] = {
    'docs': ('doc', {'.md', '.txt', '.pdf'}),
    'datasets': ('dataset', {'.jsonl', '.json', '.csv', '.txt'}),
}
CAMPAIGN_DOC_FORMATS = frozenset({'pdf', 'md', 'txt'})
FORMAT_MEDIA_TYPES: dict[str, str] = {
    'pdf': 'application/pdf',
    'md': 'text/markdown',
    'txt': 'text/plain',
}
RESERVED_CAMPAIGN_DOC_IDS = frozenset({'cuda-op-profile'})
BLOB_DIR_NAME = '.attachments'
_MANIFEST_KEYS = frozenset({'id', 'role', 'format', 'sha256', 'size_bytes', 'note'})
_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
_CAMPAIGN_ID_RE = re.compile(r'^crun-[a-f0-9]{12}$')
_NEED_ID_RE = re.compile(r'^N-[a-z0-9-]+$')
_HOST_PATH_RE = re.compile(
    r'(?<![\w./+-])(?:file:///?)?(?:~[/\\]|/(?:home|Users|root|mnt|usr|tmp|var|opt|private/(?:var|tmp))[/\\]'
    r'|[A-Za-z]:[/\\]|\\\\(?:(?:\?\\UNC\\)?[\w.-]+)\\)'
)


class AttachmentError(ValueError):
    """Raised when an upload or attachment manifest violates validation or integrity rules."""


@dataclass
class Upload:
    group: str
    filename: str
    data: bytes
    spec: dict[str, str]


def _optional(value: Any) -> Any:
    return None if isinstance(value, str) and not value.strip() else value


def is_link(path: Path) -> bool:
    """Return True for symlinks and Windows NTFS junctions."""
    is_junction = getattr(os.path, 'isjunction', None)
    return path.is_symlink() or bool(is_junction and is_junction(path))


def _check_note(note: Any, *, forbid_host_paths: bool) -> str:
    if not isinstance(note, str):
        raise AttachmentError('Invalid resource note')
    if forbid_host_paths and _HOST_PATH_RE.search(note):
        raise AttachmentError('Attachment note must not contain a host path')
    return note


def validate_metadata(
    item: dict[str, Any],
    kind: str,
    default_id: str,
    *,
    reject_reserved_ids: frozenset[str] = frozenset(),
    forbid_host_paths_in_note: bool = False,
) -> dict[str, str]:
    rid = _optional(item.get('id'))
    if rid is None:
        rid = default_id
    role = _optional(item.get('role'))
    if role is None:
        role = intent_compiler.RESOURCE_ROLES[kind][0]
    if not isinstance(rid, str) or not intent_compiler.RESOURCE_ID.fullmatch(rid):
        raise AttachmentError(f'Invalid {kind} ID')
    if rid in reject_reserved_ids:
        raise AttachmentError(f'Reserved {kind} ID: {rid}')
    if role not in intent_compiler.RESOURCE_ROLES[kind]:
        raise AttachmentError(f'Invalid {kind} role')
    spec = {'id': rid, 'role': role}
    need = _optional(item.get('satisfies_need'))
    if need is not None:
        if kind != 'dataset' or not isinstance(need, str) or not _NEED_ID_RE.fullmatch(need):
            raise AttachmentError('Invalid dataset need ID (expected N-[a-z0-9-]+)')
        spec['satisfies_need'] = need
    if _optional(item.get('note')) is not None:
        spec['note'] = _check_note(item['note'], forbid_host_paths=forbid_host_paths_in_note)
    return spec


def parse_uploads(
    payload: dict[str, Any],
    *,
    groups: tuple[str, ...] | None = None,
    reject_reserved_ids: frozenset[str] = frozenset(),
    forbid_host_paths_in_note: bool = False,
    max_count: int | None = None,
) -> list[Upload]:
    if not isinstance(payload, dict):
        raise AttachmentError('Expected JSON object')
    uploads: list[Upload] = []
    ids: set[str] = set()
    total = 0
    total_count = 0
    selected = groups if groups is not None else tuple(UPLOAD_TYPES.keys())
    for group in selected:
        kind, extensions = UPLOAD_TYPES[group]
        items = payload.get(group)
        if items is None:
            items = []
        if not isinstance(items, list):
            raise AttachmentError(f'Expected a list of {group}')
        total_count += len(items)
        if max_count is not None and total_count > max_count:
            raise AttachmentError(f'Too many attachments (maximum {max_count})')
        names: set[str] = set()
        for item in items:
            name = item.get('filename') if isinstance(item, dict) else None
            if (
                not isinstance(name, str)
                or not name.strip()
                or name != Path(name).name
                or name != PureWindowsPath(name).name
                or PureWindowsPath(name).is_reserved()
                or ':' in name
                or Path(name).suffix.lower() not in extensions
            ):
                raise AttachmentError(f'Invalid {kind} filename or extension')
            filename = re.sub(r'[^\w.-]', '_', name)
            prefix = 'ds' if kind == 'dataset' else 'doc'
            rid = intent_compiler.resource_id(f'{prefix}-{Path(name).stem}', prefix)
            if _optional(item.get('id')) is None:
                base_id = rid
                suffix = 2
                while rid in ids or rid in reject_reserved_ids:
                    rid = f'{base_id}-{suffix}'
                    suffix += 1
            spec = validate_metadata(
                item,
                kind,
                rid,
                reject_reserved_ids=reject_reserved_ids,
                forbid_host_paths_in_note=forbid_host_paths_in_note,
            )
            if spec['id'] in ids:
                raise AttachmentError('Duplicate resource ID')
            base = Path(filename)
            suffix = 2
            while filename.casefold() in names:
                filename = f'{base.stem}-{suffix}{base.suffix}'
                suffix += 1
            ids.add(spec['id'])
            names.add(filename.casefold())
            if ('content' in item) == ('content_base64' in item):
                raise AttachmentError('Supply exactly one of content or content_base64')
            encoded = 'content_base64' in item
            content = item['content_base64' if encoded else 'content']
            if not isinstance(content, str):
                raise AttachmentError('Expected string file content')
            if len(content) > (4 * ((FILE_LIMIT + 2) // 3) if encoded else FILE_LIMIT):
                raise AttachmentError('File exceeds 10 MiB')
            remaining = TOTAL_LIMIT - total
            if encoded:
                pad = 2 if content.endswith('==') else (1 if content.endswith('=') else 0)
                est_bytes = max(0, (len(content) // 4) * 3 - pad)
                if est_bytes > remaining:
                    raise AttachmentError('Upload exceeds file or total size limit')
            elif len(content) > remaining:
                raise AttachmentError('Upload exceeds file or total size limit')
            try:
                data = base64.b64decode(content, validate=True) if encoded else content.encode('utf-8')
            except ValueError:
                raise AttachmentError('Invalid file encoding') from None
            total += len(data)
            if len(data) > FILE_LIMIT or total > TOTAL_LIMIT:
                raise AttachmentError('Upload exceeds file or total size limit')
            uploads.append(Upload(group, filename, data, spec))
    return uploads


def write_intent_uploads(directory: Path, uploads: list[Upload]) -> dict[str, list[dict[str, Any]]]:
    """Write Stage-1 Intent uploads strictly inside ``directory/uploads/<group>``."""
    staged: dict[str, list[dict[str, Any]]] = {'docs': [], 'datasets': []}
    root = directory.resolve()
    uploads_raw = root / 'uploads'
    if is_link(uploads_raw):
        raise AttachmentError('Invalid upload destination')
    for upload in uploads:
        parent_raw = uploads_raw / upload.group
        if is_link(parent_raw):
            raise AttachmentError('Invalid upload destination')
        parent = parent_raw.resolve()
        if not parent.is_relative_to(root):
            raise AttachmentError('Invalid upload destination')
        parent.mkdir(parents=True, exist_ok=True)
        dest_raw = parent / upload.filename
        if is_link(dest_raw):
            raise AttachmentError('Invalid upload destination')
        dest = dest_raw.resolve()
        if dest.parent != parent or not dest.is_relative_to(root):
            raise AttachmentError('Invalid upload destination')
        with dest.open('xb') as f:
            f.write(upload.data)
        staged[upload.group].append(dict(upload.spec, path=str(dest)))
    return staged


def canonical_doc_bytes(data: bytes, fmt: str) -> bytes:
    """Match ``ground_core.py`` digest semantics 1:1 (raw for PDF, strict UTF-8 LF for md/txt)."""
    if fmt not in CAMPAIGN_DOC_FORMATS:
        raise AttachmentError(f'Unsupported attachment format: {fmt!r}')
    if not data:
        raise AttachmentError('Attachment file is empty')
    if fmt == 'pdf':
        return data
    try:
        text = data.decode('utf-8').replace('\r\n', '\n')
    except UnicodeDecodeError as exc:
        raise AttachmentError('Text attachment must be valid UTF-8') from exc
    if not text.strip():
        raise AttachmentError('Text attachment is blank')
    return text.encode('utf-8')


def _ensure_safe_dir(raw_path: Path, anchor: Path, label: str) -> Path:
    if is_link(raw_path):
        raise AttachmentError(f'{label} must not be a symlink or junction')
    resolved = raw_path.resolve()
    if not resolved.is_relative_to(anchor):
        raise AttachmentError(f'{label} escapes managed attachment root')
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _verify_file_bytes(
    raw_path: Path,
    expected_parent: Path,
    *,
    expected_sha256: str,
    expected_size: int,
    label: str,
    require_private_inode: bool = False,
) -> bytes:
    if is_link(expected_parent) or is_link(raw_path):
        raise AttachmentError(f'{label} must not be a symlink or junction')
    resolved_parent = expected_parent.resolve()
    resolved = raw_path.resolve()
    if resolved.parent != resolved_parent or not resolved.is_relative_to(resolved_parent):
        raise AttachmentError(f'{label} escapes expected directory')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
    try:
        fd = os.open(raw_path, flags)
    except FileNotFoundError:
        raise AttachmentError(f'{label} is missing') from None
    except OSError as exc:
        raise AttachmentError(f'{label} could not be opened safely ({type(exc).__name__})') from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise AttachmentError(f'{label} is not a regular file')
        reparse = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)
        if reparse and (getattr(st, 'st_file_attributes', 0) & reparse):
            raise AttachmentError(f'{label} must not be a symlink or junction')
        if require_private_inode and st.st_nlink != 1:
            raise AttachmentError(f'{label} must have a private inode (hard links prohibited)')
        if st.st_size != expected_size:
            raise AttachmentError(f'{label} failed digest or size integrity verification')
        with os.fdopen(fd, 'rb', closefd=False) as f:
            data = f.read(expected_size + 1)
    finally:
        os.close(fd)
    actual_sha = hashlib.sha256(data).hexdigest()
    if len(data) != expected_size or actual_sha != expected_sha256:
        raise AttachmentError(f'{label} failed digest or size integrity verification')
    return data


def _set_readonly(path: Path) -> None:
    try:
        os.chmod(path, 0o444)
    except OSError:
        os.chmod(path, stat.S_IREAD)


def _write_immutable_file(
    dest: Path,
    parent: Path,
    data: bytes,
    expected_sha256: str,
    label: str,
    *,
    require_private_inode: bool = False,
) -> None:
    if is_link(parent) or is_link(dest):
        raise AttachmentError(f'{label} must not be a symlink or junction')
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
    try:
        fd = os.open(dest, flags, 0o444)
    except FileExistsError:
        _verify_file_bytes(
            dest,
            parent,
            expected_sha256=expected_sha256,
            expected_size=len(data),
            label=label,
            require_private_inode=require_private_inode,
        )
        return
    try:
        with os.fdopen(fd, 'wb', closefd=False) as f:
            f.write(data)
            f.flush()
        if hasattr(os, 'fchmod'):
            os.fchmod(fd, 0o444)
    except Exception:
        os.close(fd)
        try:
            dest.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    else:
        os.close(fd)
        if not hasattr(os, 'fchmod'):
            _set_readonly(dest)


def _blob_dir(wave_root: Path) -> tuple[Path, Path]:
    root = wave_root.resolve()
    att_root = _ensure_safe_dir(root / BLOB_DIR_NAME, root, 'Attachment store directory')
    bdir = _ensure_safe_dir(att_root / 'sha256', att_root, 'Attachment blob directory')
    return root, bdir


def stage_campaign_attachments(wave_root: Path, payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate and immutably stage campaign documents in ``<wave_root>/.attachments/sha256/``."""
    uploads = parse_uploads(
        payload,
        groups=('docs',),
        reject_reserved_ids=RESERVED_CAMPAIGN_DOC_IDS,
        forbid_host_paths_in_note=True,
        max_count=MAX_MANIFEST_ENTRIES,
    )
    if not uploads:
        raise AttachmentError('Provide at least one document in docs')

    _, bdir = _blob_dir(Path(wave_root))
    descriptors: list[dict[str, Any]] = []
    for upload in uploads:
        fmt = Path(upload.filename).suffix.lower().lstrip('.')
        canon = canonical_doc_bytes(upload.data, fmt)
        sha = hashlib.sha256(canon).hexdigest()
        size_bytes = len(canon)
        blob_path = bdir / f'{sha}.{fmt}'
        _write_immutable_file(
            blob_path, bdir, canon, sha, f'Staged blob {sha[:12]}.{fmt}', require_private_inode=True,
        )
        entry: dict[str, Any] = {
            'id': upload.spec['id'],
            'role': upload.spec['role'],
            'format': fmt,
            'sha256': sha,
            'size_bytes': size_bytes,
        }
        if 'note' in upload.spec:
            entry['note'] = upload.spec['note']
        descriptors.append(entry)
    return validate_manifest(descriptors)


def validate_manifest(raw_attachments: Any) -> list[dict[str, Any]]:
    """Validate a digest-pinned manifest-only attachment list (zero inline bytes, zero host paths)."""
    if raw_attachments is None:
        return []
    if not isinstance(raw_attachments, list):
        raise AttachmentError('attachments must be a list of manifest objects')
    if len(raw_attachments) > MAX_MANIFEST_ENTRIES:
        raise AttachmentError(f'Too many attachments (maximum {MAX_MANIFEST_ENTRIES})')

    allowed_roles = set(intent_compiler.RESOURCE_ROLES['doc'])
    seen_ids: set[str] = set()
    total_bytes = 0
    out: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_attachments):
        if not isinstance(raw, dict):
            raise AttachmentError(f'attachments[{idx}] must be an object')
        extra_keys = set(raw.keys()) - _MANIFEST_KEYS
        if extra_keys:
            raise AttachmentError(f'attachments[{idx}] contains forbidden or unknown field(s): {sorted(extra_keys)}')
        did = raw.get('id')
        if not isinstance(did, str) or not intent_compiler.RESOURCE_ID.fullmatch(did):
            raise AttachmentError(f'attachments[{idx}].id is invalid')
        if did in RESERVED_CAMPAIGN_DOC_IDS:
            raise AttachmentError(f'Reserved attachment ID: {did}')
        if did in seen_ids:
            raise AttachmentError(f'Duplicate attachment ID: {did}')
        seen_ids.add(did)

        role = raw.get('role')
        if not isinstance(role, str) or role not in allowed_roles:
            raise AttachmentError(f'attachments[{idx}].role is invalid')
        fmt = raw.get('format')
        if not isinstance(fmt, str) or fmt not in CAMPAIGN_DOC_FORMATS:
            raise AttachmentError(f'attachments[{idx}].format is invalid')
        sha = raw.get('sha256')
        if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
            raise AttachmentError(f'attachments[{idx}].sha256 must be 64 lowercase hex characters')
        size_bytes = raw.get('size_bytes')
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or not (1 <= size_bytes <= FILE_LIMIT):
            raise AttachmentError(f'attachments[{idx}].size_bytes must be an integer between 1 and {FILE_LIMIT}')
        total_bytes += size_bytes
        if total_bytes > TOTAL_LIMIT:
            raise AttachmentError('Total attachment size exceeds 25 MiB limit')

        entry: dict[str, Any] = {
            'id': did,
            'role': role,
            'format': fmt,
            'sha256': sha,
            'size_bytes': size_bytes,
        }
        if 'note' in raw and raw['note'] is not None:
            entry['note'] = _check_note(raw['note'], forbid_host_paths=True)
        out.append(entry)
    return out


def _campaign_attachments_dir(wave_root: Path, campaign_id: str, *, create: bool) -> Path:
    if not isinstance(campaign_id, str) or not _CAMPAIGN_ID_RE.fullmatch(campaign_id):
        raise AttachmentError('Invalid campaign_id for attachment storage')
    root = wave_root.resolve()
    camp_raw = root / campaign_id
    att_raw = camp_raw / 'attachments'
    if is_link(camp_raw) or is_link(att_raw):
        raise AttachmentError('Campaign attachments directory must not be a symlink or junction')
    camp_resolved = camp_raw.resolve()
    if camp_resolved.parent != root or not camp_resolved.is_relative_to(root):
        raise AttachmentError('Campaign directory escapes wave root')
    att_resolved = att_raw.resolve()
    if att_resolved.parent != camp_resolved or not att_resolved.is_relative_to(root):
        raise AttachmentError('Campaign attachments directory escapes wave root')
    if create:
        att_resolved.mkdir(parents=True, exist_ok=True)
    return att_resolved


def materialize_campaign_attachments(
    wave_root: Path,
    campaign_id: str,
    manifest: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Verify staged content-addressed blobs and link/copy immutably into ``<wave_root>/<campaign_id>/attachments/``."""
    clean = validate_manifest(manifest)
    if not clean:
        return []
    root = Path(wave_root).resolve()
    att_root_raw = root / BLOB_DIR_NAME
    bdir_raw = att_root_raw / 'sha256'
    if is_link(att_root_raw) or is_link(bdir_raw):
        raise AttachmentError('Attachment blob directory must not be a symlink or junction')
    bdir = bdir_raw.resolve()
    if not bdir.is_relative_to(root) or not bdir.is_dir():
        raise AttachmentError('Attachment blob store is unavailable')

    dest_dir = _campaign_attachments_dir(root, campaign_id, create=True)
    for entry in clean:
        did, fmt, sha, size_bytes = entry['id'], entry['format'], entry['sha256'], entry['size_bytes']
        blob_path = bdir / f'{sha}.{fmt}'
        blob_bytes = _verify_file_bytes(
            blob_path,
            bdir,
            expected_sha256=sha,
            expected_size=size_bytes,
            label=f'Staged attachment blob for {did}',
            require_private_inode=True,
        )
        dest_path = dest_dir / f'{did}.{fmt}'
        _write_immutable_file(
            dest_path,
            dest_dir,
            blob_bytes,
            sha,
            f'Campaign attachment {did}',
            require_private_inode=True,
        )
    return clean


def resolve_campaign_attachment_files(
    wave_root: Path,
    campaign_id: str,
    manifest: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Re-verify staged campaign attachment files before launch or Scheduler ingestion."""
    clean = validate_manifest(manifest)
    if not clean:
        return []
    dest_dir = _campaign_attachments_dir(Path(wave_root), campaign_id, create=False)
    resolved_rows: list[dict[str, Any]] = []
    for entry in clean:
        did, fmt, sha, size_bytes = entry['id'], entry['format'], entry['sha256'], entry['size_bytes']
        path = dest_dir / f'{did}.{fmt}'
        data = _verify_file_bytes(
            path,
            dest_dir,
            expected_sha256=sha,
            expected_size=size_bytes,
            label=f'Campaign attachment {did}',
            require_private_inode=True,
        )
        resolved_rows.append({
            'entry': entry,
            'path': path.resolve(),
            'bytes': data,
            'media_type': FORMAT_MEDIA_TYPES[fmt],
        })
    return resolved_rows
