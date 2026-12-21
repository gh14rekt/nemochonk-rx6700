#!/usr/bin/env python3
"""Restore catalogued historical evidence from exact Git blobs, without network or extraction."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile

DEFAULT_CATALOG = Path(__file__).with_name('evidence_archive.json.gz')


def load_catalog(path: Path) -> dict:
    raw = path.read_bytes()
    data = json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)
    if data.get('schema_version') != 1:
        raise ValueError('unsupported evidence catalog schema')
    fields = ['path', 'git_blob', 'sha256', 'bytes', 'mode', 'unit']
    if data.get('columns') != fields:
        raise ValueError('unsupported evidence catalog columns')
    entries = [dict(zip(fields, row, strict=True)) for row in data['files']]
    if len({x['path'] for x in entries}) != len(entries):
        raise ValueError('duplicate evidence path')
    for entry in entries:
        relative_path(entry['path'])
        if entry['mode'] not in ('100644', '100755'):
            raise ValueError('unsupported evidence file mode')
    data['entries'] = entries
    return data


def relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or '..' in path.parts or str(path) != value:
        raise ValueError(f'unsafe or noncanonical relative path: {value!r}')
    return path


def git(repo: Path, *args: str) -> bytes:
    result = subprocess.run(['git', '-C', str(repo), *args], capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors='replace').strip() or 'Git command failed')
    return result.stdout


def restore(repo: Path, base: str, entry: dict, output: Path) -> dict:
    path = relative_path(entry['path'])
    records = git(repo, 'ls-tree', '-z', base, '--', str(path)).split(b'\0')
    if len(records) != 2 or not records[0]:
        raise ValueError(f'base/path entry missing: {path}')
    info, recorded_path = records[0].split(b'\t', 1)
    mode, kind, blob = info.decode().split()
    if recorded_path.decode() != str(path) or kind != 'blob' or blob != entry['git_blob'] or mode != entry['mode']:
        raise ValueError(f'base/path blob or mode mismatch: {path}')
    content = git(repo, 'cat-file', 'blob', blob)
    digest = hashlib.sha256(content).hexdigest()
    if len(content) != entry['bytes'] or digest != entry['sha256']:
        raise ValueError(f'byte identity mismatch: {path}')
    destination = output / path
    if not destination.resolve().is_relative_to(output):
        raise ValueError(f'destination escapes output root: {path}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.resolve().is_relative_to(output) or destination.is_symlink():
        raise ValueError(f'symlink destination refused: {path}')
    mode = 0o755 if entry['mode'] == '100755' else 0o644
    if destination.exists():
        if not destination.is_file() or destination.read_bytes() != content:
            raise ValueError(f'refusing to overwrite differing content: {path}')
        if destination.stat().st_mode & 0o777 != mode:
            raise ValueError(f'existing file has a different mode: {path}')
        action = 'verified_existing'
    else:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.restore-', delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.chmod(mode)
            # Hard-link creation is exclusive: never replace an existing destination.
            os.link(temporary, destination)
            action = 'restored'
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return dict(path=str(path), destination=str(destination), bytes=len(content),
                sha256=digest, git_blob=blob, mode=entry['mode'], action=action)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='*', help='exact original repository paths')
    parser.add_argument('--unit', action='append', default=[], help='restore/list one archive unit, e.g. A02')
    parser.add_argument('--list', action='store_true', help='list selected catalog paths; no writes')
    parser.add_argument('--output', type=Path, help='destination root; original relative paths are preserved')
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1], help='Git checkout containing the immutable base')
    parser.add_argument('--catalog', type=Path, default=DEFAULT_CATALOG)
    args = parser.parse_args(argv)
    try:
        catalog = load_catalog(args.catalog)
        wanted = set(args.paths)
        units = set(args.unit)
        for path in wanted:
            relative_path(path)
        entries = catalog['entries']
        missing = wanted - {x['path'] for x in entries}
        unknown = units - {x['unit'] for x in entries}
        if missing or unknown:
            raise ValueError(f'uncatalogued paths/units: {sorted(missing | unknown)}')
        selected = [x for x in entries if x['path'] in wanted or x['unit'] in units]
        if args.list:
            for entry in selected if wanted or units else entries:
                print(f"{entry['unit']}\t{entry['bytes']}\t{entry['path']}")
            return 0
        if not selected or args.output is None:
            parser.error('restoration requires paths or --unit and an explicit --output root')
        base = catalog['base_sha']
        try:
            git(args.repo, 'rev-parse', '--verify', f'{base}^{{commit}}')
        except ValueError as error:
            raise ValueError(f'immutable base unavailable; fetch {base} from {catalog["repository"]} first') from error
        output = args.output.resolve()
        for entry in selected:
            print(json.dumps(restore(args.repo, base, entry, output), sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f'evidence restore: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
