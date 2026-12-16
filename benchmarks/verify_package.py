#!/usr/bin/env python3
# Modified by Hygon Information Technology Co., Ltd., 2026.
"""Verify exact source/binary hashes and forbid accidental RAW overlay drift."""
from pathlib import Path
import hashlib
import json
import os
import argparse

from native_artifacts import SHA256, check_release_bytes, is_library

ROOT = Path(__file__).resolve().parents[1]
if os.name == 'nt' and not str(ROOT).startswith('\\\\?\\'):
    ROOT = Path('\\\\?\\'+str(ROOT))


def verify_native(manifest):
    """Check both the source recipe closure and any locally built runtime."""
    files = manifest['files']
    key = 'kvserve/operators/native_build.json'
    plan = json.loads((ROOT / key).read_bytes())
    source = 'native_build' in manifest
    recipes = json.loads((ROOT / 'kvserve/operators/pd/fp8_128k/libraries.json').read_bytes())
    assert set(recipes) == {name for name, s in plan['libraries'].items() if s['builder'] == 'fp8'}
    expected = {}
    external = {}
    assert not plan['libraries'].keys() & plan['external'].keys()
    for name, spec in plan['libraries'].items():
        if spec['builder'] == 'fp8':
            recipe = recipes[name]
            assert spec['paths'] == [recipe['runtime']] and spec['reference_sha256'] == recipe['elf_sha256'], name
            assert files['kvserve/operators/pd/fp8_128k/src/' + recipe['source']] == recipe['sha256'], name
        elif 'source' in spec:
            unit = spec['source']
            assert (unit if unit.startswith('kvserve/') else 'kvserve/operators/' + unit) in files, name
        for rel in spec['paths']:
            assert rel not in expected and Path(rel).name == name, rel
            assert not Path(rel).is_absolute() and '..' not in Path(rel).parts, rel
            expected[rel] = spec['reference_sha256']
    for name, spec in plan['external'].items():
        assert SHA256.fullmatch(spec['reference_sha256']) and spec['required_exports'], name
        assert spec['paths'], name
        for rel in spec['paths']:
            dest = Path(rel)
            assert not dest.is_absolute() and '..' not in dest.parts and dest.name == name, rel
            assert rel not in expected and rel not in external, rel
            external[rel] = None
    all_native = expected | external
    packaged = {p for p in files if is_library(p)}
    assert packaged == (set() if source else set(all_native)), 'Unexpected or missing native paths'
    if source:
        assert manifest['native_build'] == key
    else:
        receipt = manifest['local_build']
        assert receipt['binaries'] == {rel: files[rel] for rel in all_native}
        approved = receipt['external_libraries']
        assert approved['version'] and SHA256.fullmatch(approved['lock_sha256'])
        assert approved['sha256'].keys() == plan['external'].keys()
        for name, spec in plan['external'].items():
            pin = approved['sha256'][name]
            assert SHA256.fullmatch(pin) and pin != spec['reference_sha256'], name
            assert all(files[rel] == pin for rel in spec['paths']), name
    available = all_native | files
    maps = json.loads((ROOT / 'kvserve/FILE_MAP.json').read_bytes())
    for group in maps.values():
        for rel in group.values():
            assert rel in available, rel
    profile = json.loads((ROOT / 'benchmarks/pd/fp8_128k/profile.json').read_bytes())
    assert profile['runtime'] == {dst: available[rel] for dst, rel in maps['pd_fp8_128k'].items()}


def main():
    if not __debug__:
        raise SystemExit('Package verification requires Python assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', action='store_true', help='Also stream-verify the large Docker archive.')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf-8'))
    for rel, target in manifest.get('symlinks', {}).items():
        alias = ROOT / rel
        assert alias.is_symlink() and os.readlink(alias) == target and alias.resolve().is_relative_to(ROOT), rel
    for rel, sha in manifest['files'].items():
        path = ROOT/rel
        assert path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT), rel
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == sha, rel
        check_release_bytes(rel, data)
    verify_native(manifest)
    allowed = set(manifest['files']) | set(manifest.get('symlinks', {})) | set(manifest.get('external_artifacts', {})) | {'MANIFEST.json'}
    unexpected = []
    for directory, subdirs, files in os.walk(ROOT):
        subdirs[:] = [name for name in subdirs if name != '.git']
        for name in subdirs:
            path = Path(directory)/name
            if path.is_symlink() and path.relative_to(ROOT).as_posix() not in allowed:
                unexpected.append(path.relative_to(ROOT).as_posix())
        for name in files:
            rel = (Path(directory) / name).relative_to(ROOT).as_posix()
            if rel not in allowed and not (Path(rel).suffix == '.pyc' and '__pycache__' in Path(rel).parts):
                unexpected.append(rel)
    assert not unexpected, ('Unlisted delivery files', unexpected[:20])
    for name in ('kvserve/adapters/raw_store', 'sglang/raw_compat'):
        folder = ROOT/name
        m = json.loads((folder/'MANIFEST.json').read_text())
        for rel, sha in m['files'].items():
            assert hashlib.sha256((folder/rel).read_bytes()).hexdigest() == sha, rel
    assert manifest['image'] == 'sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5'
    if args.images:
        for rel, info in manifest.get('external_artifacts', {}).items():
            digest = hashlib.sha256()
            with (ROOT/rel).open('rb') as f:
                for chunk in iter(lambda:f.read(8<<20), b''):
                    digest.update(chunk)
            assert digest.hexdigest() == info['sha256'], rel
    print(json.dumps(dict(passed=True, files=len(manifest['files']),
                         mode='source' if 'native_build' in manifest else 'runtime',
                         native_files=sum(is_library(p) for p in manifest['files']),
                         image=manifest['image'], image_archive_verified=args.images,
                         gpu_benchmark_started=False)))


if __name__ == '__main__':
    main()
