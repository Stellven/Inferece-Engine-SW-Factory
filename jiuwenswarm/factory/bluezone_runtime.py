"""Engine executable and library pins for the fresh Bluezone Lab."""
import hashlib
import os
from pathlib import Path
import re
import tempfile

from .lab_build import sha256_file


LIBRARY = re.compile(r'[A-Za-z0-9_+.-]+\.so(?:\.[A-Za-z0-9_+.-]+)?')
EXECUTABLE = '@executable'


def precheck_runtime_addition(patch, *, mode):
    """Reject a bad new file before importing the bundled engine history.

    Only additions can be read from an empty index. This check cannot admit a
    source. The full patch and its expected tree are always verified on success.
    """
    from .bluezone_screen import RUNTIME_FILE
    from .lab_build import BuildError, _git

    if not patch.stat().st_size:
        return
    with tempfile.TemporaryDirectory(prefix='bluezone-addition-') as scratch:
        _git(scratch, 'init', '-q', '--bare', '--template=')
        try:
            _git(scratch, 'apply', '--cached', '--whitespace=nowarn', f'--include={RUNTIME_FILE}',
                 str(patch.resolve()))
        except BuildError:
            # Modifications and deletions need the base index in runtime_from_patch.
            return
        _runtime_at_tree(scratch, _git(scratch, 'write-tree'), mode)


def runtime_from_patch(repo, base, patch, *, expected_tree=None, mode='managed'):
    """Source custody validates runtime only. Lab owns the activation decision."""
    return inspect_patch(repo, base, patch, expected_tree=expected_tree, mode=mode)[0]


# Mask quoted text and comments before scanning statements. A separator inside
# a diagnostic string must never turn the rest of the message into source code.
_CPP_LITERAL = re.compile(
    r'//[^\n]*|/\*.*?(?:\*/|\Z)|R"(?P<tag>[^\s()\\]{0,16})\(.*?\)(?P=tag)"'
    r"""|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""", re.DOTALL,
)
_DIAGNOSTIC = re.compile(
    r'(?:(?:GGML|LLAMA)_LOG_\w+|LOG_(?:INF|DBG|WRN|ERR)|(?:std::)?printf)\s*\('
    r'|(?:std::)?fprintf\s*\(\s*stderr\b|std::(?:cout|cerr)\s*<<'
)
_TRIVIAL = re.compile(
    r'[\s{}();,]+|(?:(?:static\s+)?(?:const\s+)?bool\s+)?\w+\s*=\s*(?:true|false)\s*;|return\s*;'
)
_GUARD = re.compile(r'if\s*\(')


def _has_work(added):
    """Discount logging and its guards, preserving other statements in the same block."""
    code = _CPP_LITERAL.sub(lambda m: ' ' if m[0].startswith('/') else '""', added)
    pos = 0
    while pos < len(code):
        if match := _TRIVIAL.match(code, pos):
            pos = match.end()
        elif match := _GUARD.match(code, pos):
            # A condition may contain nested calls such as getenv(). Inspect the body.
            pos, depth = match.end(), 1
            while depth and pos < len(code):
                depth += (code[pos] == '(') - (code[pos] == ')')
                pos += 1
        elif _DIAGNOSTIC.match(code, pos):
            end = code.find(';', pos)
            if end < 0:
                return False
            pos = end + 1
        else:
            return True
    return False


def substantive_patch(diff):
    """Inspect contiguous additions in the verified zero-context diff, excluding runtime."""
    if not diff:
        return None
    added = []
    for line in diff.decode('utf-8', errors='replace').splitlines():
        if line.startswith('+') and not line.startswith('+++ '):
            added.append(line[1:])
        elif added:
            if _has_work('\n'.join(added)):
                return True
            added.clear()
    return _has_work('\n'.join(added))


def inspect_patch(repo, base, patch, *, expected_tree=None, mode='managed'):
    """Read the post-image from the sealed patch, without checking out or running candidate code."""
    from .bluezone_screen import RUNTIME_FILE
    from .lab_build import _git

    # Borrow the base objects without writing to the Actor's checkout or the Lab mirror.
    with tempfile.TemporaryDirectory(prefix='bluezone-runtime-') as scratch:
        objects = _git(repo, 'rev-parse', '--path-format=absolute', '--git-path', 'objects')
        _git(scratch, 'init', '-q', '--bare', '--template=')
        (Path(scratch) / 'objects/info/alternates').write_text(objects + '\n')
        _git(scratch, 'read-tree', base)
        if patch.stat().st_size:
            _git(scratch, 'apply', '--cached', '--whitespace=nowarn', str(patch.resolve()))
        tree = _git(scratch, 'write-tree')
        if expected_tree is not None and tree != expected_tree:
            raise ValueError('Bluezone runtime source differs from the admitted tree')
        runtime = _runtime_at_tree(scratch, tree, mode)
        substantive = None
        if expected_tree is not None:
            diff = _git(scratch, 'diff', '--no-color', '--no-ext-diff', '--no-textconv', '-U0',
                        base, tree, '--', f':(exclude){RUNTIME_FILE}', binary=True)
            substantive = substantive_patch(diff)
        return runtime, substantive


def _runtime_at_tree(scratch, tree, mode):
    from .bluezone_screen import MAX_RUNTIME_BYTES, RUNTIME_FILE, validate_runtime_file
    from .lab_build import _git

    entry = _git(scratch, 'ls-tree', '-l', tree, '--', RUNTIME_FILE)
    if not entry:
        return None
    permissions, kind, oid, size = entry.split('\t', 1)[0].split()
    if (permissions, kind) != ('100644', 'blob') or int(size) > MAX_RUNTIME_BYTES:
        raise ValueError(f'{RUNTIME_FILE} must be a regular 100644 file of at most {MAX_RUNTIME_BYTES} bytes')
    return validate_runtime_file(_git(scratch, 'cat-file', 'blob', oid, binary=True), mode=mode)


def library_manifest(binary):
    """Pin loader-visible shared objects, including their local SONAME aliases."""
    app = binary.parent.resolve(strict=True)
    manifest = {}
    digests = {}
    for path in sorted(app.iterdir()):
        if not LIBRARY.fullmatch(path.name):
            continue
        target = path.resolve(strict=True)
        if target.parent != app or not target.is_file():
            raise ValueError('Bluezone runtime library must resolve within its app directory')
        if target not in digests:
            digests[target] = sha256_file(target)
        manifest[path.name] = digests[target]
    return manifest


def engine_libraries(binary):
    """Native compiled deliveries can keep app libraries alongside the executable or in lib/."""
    result = library_manifest(binary)
    subdir = binary.parent / 'lib'
    if subdir.is_dir():
        if subdir.is_symlink():
            raise ValueError('Native runtime library directory must belong to its build')
        result.update({'lib/' + name: sha for name, sha in library_manifest(subdir / binary.name).items()})
    return result


def verify_libraries(binary, expected, *, include_lib=False):
    observed = engine_libraries(binary) if include_lib else library_manifest(binary)
    if observed != expected:
        raise ValueError('Bluezone runtime libraries differ from the admitted manifest')


def _cuda_search_directory(root):
    search = root / 'lib64'
    if not search.exists() and not search.is_symlink():
        return None
    directory = search.resolve(strict=True)
    if not directory.is_relative_to(root):
        raise ValueError('Bluezone CUDA lib64 must resolve within the configured toolkit')
    return directory


def cuda_library_manifest(cuda):
    """Pin the configured loader directory, including aliases and their mapping targets."""
    root = cuda.resolve(strict=True)
    directory = _cuda_search_directory(root)
    if directory is None:
        return {}
    manifest, digests = {}, {}
    for path in sorted(directory.iterdir()):
        if not LIBRARY.fullmatch(path.name):
            continue
        target = path.resolve(strict=True)
        if not target.is_relative_to(root) or not target.is_file():
            raise ValueError('Bluezone CUDA runtime library must resolve within the configured toolkit')
        if target not in digests:
            digests[target] = sha256_file(target)
        manifest[f'cuda/lib64/{path.name}'] = digests[target]
        manifest[f'cuda/{target.relative_to(root)}'] = digests[target]
    return manifest


def verify_trace(trace, libraries, executable_sha256):
    expected = {**libraries, EXECUTABLE: executable_sha256}
    if (not isinstance(trace, dict) or trace.get(EXECUTABLE) != executable_sha256
            or any(key not in expected or expected[key] != digest for key, digest in trace.items())):
        raise ValueError('Bluezone runtime mapping lacks the admitted executable or contains unpinned code')


def _mapped_digest(path, identity, digests):
    with path.open('rb') as source:
        stat = os.fstat(source.fileno())
        if (os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino) != identity:
            raise ValueError('Bluezone runtime library or executable was replaced while mapped')
        key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if key not in digests:
            digests[key] = hashlib.file_digest(source, 'sha256').hexdigest()
            after = os.fstat(source.fileno())
            if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != key[2:]:
                raise ValueError('Bluezone mapped code changed while it was being verified')
    return digests[key]


def loaded_libraries(pid, binary, cuda, expected, *, digests=None):
    """Verify mapped toolkit and app code against the admitted bytes and mapped inode."""
    binary = binary.resolve(strict=True)
    app = binary.parent.resolve(strict=True)
    cuda = cuda.resolve(strict=True)
    cuda_search = _cuda_search_directory(cuda)
    system = (Path('/usr/lib'), Path('/usr/lib64'), Path('/lib'), Path('/lib64'))
    if digests is None:
        digests = {}
    loaded = {}
    for line in Path(f'/proc/{pid}/maps').read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or 'x' not in fields[1] or not fields[5].startswith('/'):
            continue
        path = Path(fields[5])
        if path == binary:
            key = EXECUTABLE
        elif path.parent == app:
            key = path.name
        elif path.parent == app / 'lib':
            key = f'lib/{path.name}'
        elif path.is_relative_to(cuda) and ((cuda_search and path.is_relative_to(cuda_search))
                                           or f'cuda/{path.relative_to(cuda)}' in expected):
            key = f'cuda/{path.relative_to(cuda)}'
        elif any(path.is_relative_to(root) for root in system):
            continue
        else:
            raise ValueError('Bluezone engine mapped code outside its verified runtime directories')
        if not path.is_file():
            raise ValueError('Bluezone mapped code is no longer available at its recorded path')
        major, minor = (int(value, 16) for value in fields[3].split(':'))
        digest = _mapped_digest(path, (major, minor, int(fields[4])), digests)
        if key != EXECUTABLE and digest != expected.get(key):
            raise ValueError('Bluezone loaded a runtime library outside its admitted manifest')
        if key in loaded and loaded[key] != digest:
            raise ValueError('Bluezone mappings disagree on the identity of loaded code')
        loaded[key] = digest
    if EXECUTABLE not in loaded:
        raise ValueError('Bluezone runtime mapping did not contain the measured executable')
    return loaded


def package_managed_build(build, binary, directory):
    """Seal a local Bluezone build with its recorded source and toolchain provenance."""
    import json
    import tarfile
    import tempfile

    binary = Path(binary)
    if build.get('status') != 'succeeded' or build.get('image_built') is not False:
        raise ValueError('Only a successful native build can be packaged')
    source = {name: build[name] for name in ('base_commit', 'head_tree')}
    if any(not re.fullmatch(r'[0-9a-f]{40}', value) for value in source.values()):
        raise ValueError('Invalid local build source identity')
    verify_libraries(binary, build['runtime_libraries'])
    if sha256_file(binary) != build['executable_sha256']:
        raise ValueError('Bluezone executable differs from its build receipt')
    files = {binary.name: build['executable_sha256'], **build['runtime_libraries']}
    manifest = dict(schema='factory.bluezone-local-engine/1', source=source,
                    executable=binary.name, files={'bin/' + k: v for k, v in sorted(files.items())},
                    recipe=build['recipe'], flags=build['flags'], toolchain=build['toolchain'])
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / (identity + '.tar')
    # Write a fresh archive atomically; identical builds produce identical bytes.
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temp:
        staged = Path(temp.name)
    try:
        with tarfile.open(staged, 'w', dereference=True) as tar:
            for name, digest in manifest['files'].items():
                path = binary.parent / Path(name).name
                if not path.resolve(strict=True).is_relative_to(binary.parent.resolve()):
                    raise ValueError('Runtime file escapes its staged application')
                with path.open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                        raise ValueError('Runtime file changed during packaging')
                    stream.seek(0)
                    info = tar.gettarinfo(str(path), arcname=name)
                    info.uid = info.gid = info.mtime = 0
                    info.uname = info.gname = ''
                    tar.addfile(info, stream)
            import io
            data = (json.dumps(manifest, sort_keys=True) + '\n').encode()
            info = tarfile.TarInfo('manifest.json')
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        if archive.exists():
            if sha256_file(archive) != sha256_file(staged):
                raise ValueError('Existing local engine archive differs from this build')
        else:
            os.replace(staged, archive)
        return dict(path=str(archive), sha256=sha256_file(archive), size=archive.stat().st_size)
    finally:
        staged.unlink(missing_ok=True)


def unpack_managed_build(archive, destination):
    """Verify a locally sealed archive and stage its executable for measurement."""
    import json
    import shutil
    import tarfile

    descriptor = archive
    archive = Path(descriptor['path'])
    if archive.stat().st_size != descriptor['size'] or sha256_file(archive) != descriptor['sha256']:
        raise ValueError('Local engine archive differs from its receipt')
    destination = Path(destination)
    with tarfile.open(archive, 'r:') as tar:
        members = tar.getmembers()
        names = [item.name for item in members]
        if len(names) != len(set(names)) or any(not item.isfile() for item in members):
            raise ValueError('Invalid local engine archive members')
        manifest_member = tar.getmember('manifest.json')
        if manifest_member.size > 1024 * 1024:
            raise ValueError('Local engine manifest too large')
        manifest = json.load(tar.extractfile(manifest_member))
        files = manifest.get('files')
        if (manifest.get('schema') != 'factory.bluezone-local-engine/1' or not isinstance(files, dict)
                or set(names) != {'manifest.json', *files}
                or any(not name.startswith('bin/') or Path(name).name != name[4:] for name in files)
                or 'bin/' + manifest.get('executable', '') not in files):
            raise ValueError('Invalid local engine archive manifest')
        destination.mkdir(parents=True, exist_ok=False)
        for name, digest in files.items():
            target = destination / Path(name).name
            with tar.extractfile(name) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)
            if sha256_file(target) != digest:
                raise ValueError('Local engine archive file differs from its manifest')
            target.chmod(tar.getmember(name).mode & 0o777)
    return destination / manifest['executable']
