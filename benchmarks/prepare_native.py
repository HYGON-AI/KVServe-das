#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Build a private gfx936 runtime from a verified KVServe source delivery."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / 'kvserve/operators'
PROFILE = 'benchmarks/pd/fp8_128k/profile.json'
OVERLAY = 'kvserve/adapters/pd/fp8_128k/lc-overlay/'
QUALITY = 'quality-evaluation'
SCRIPTS = {
    'fp8': ('pd/fp8_128k/build.py',),
    'd256': ('pd/d256/build.sh',),
    'selected153': ('selected153/build.sh',),
    'team': ('team/operators/build_runtime.py', '--out'),
    'r40': ('store_r40/build.sh',),
    'cache': ('store_cache_read/cache_build.sh',),
    'rows': ('store_page_rows/idx_build.sh',),
}


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_one(spec, dst):
    unit = spec['source']
    src = (ROOT if unit.startswith('kvserve/') else OPS) / unit
    argv = ['cc', '-O3', '-fPIC', '-shared', '-pthread']
    if spec['builder'] == 'hip':
        lc = OPS / 'lc67'
        argv[0] = 'hipcc'
        argv.extend(['-std=c++17', '--offload-arch=gfx936'])
        for folder in (lc, lc / 'include', lc / 'lc-source'):
            argv.append('-I' + str(folder))
    elif spec['builder'] == 'python':
        argv.append('-I' + sysconfig.get_path('include'))
        if src.suffix == '.cpp':
            argv[0] = 'c++'
            argv.append('-std=c++17')
    elif spec['builder'] != 'cc':
        raise ValueError('Unknown build rule for ' + unit)
    subprocess.run([*argv, src, *spec.get('flags', []), '-o', dst], check=True)


def build(scratch, libraries):
    # Script groups share compilation work. One artifact may have multiple mounts.
    for kind, (script, *args) in SCRIPTS.items():
        if any(spec['builder'] == kind for spec in libraries.values()):
            tool = sys.executable if script.endswith('.py') else 'bash'
            subprocess.run([tool, OPS / script, *args, scratch / kind], check=True)
    for name, spec in libraries.items():
        kind = spec['builder']
        path = scratch / kind / name
        if kind not in SCRIPTS:
            path.parent.mkdir(exist_ok=True)
            compile_one(spec, path)
        # The FP8 builder checks the entire dynamic export set, including C++.
        if kind != 'fp8':
            symbols = subprocess.check_output(['nm', '-D', '--defined-only', path], text=True)
            missing = set(spec['required_exports']) - {s.split()[-1] for s in symbols.splitlines() if s.strip()}
            if missing:
                raise ValueError(f'{name}: missing exports {sorted(missing)}')
        yield path, spec


def copy_sources(dest, manifest, quality_only):
    for rel, expected in manifest['files'].items():
        if quality_only and not rel.startswith(QUALITY + '/'):
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, target)
        if sha(target) != expected:
            raise ValueError('Source changed: ' + rel)
    if not quality_only:
        for rel, link in manifest['symlinks'].items():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).symlink_to(link)


def bind_runtime(dest, manifest, replacements):
    files = manifest['files']
    # Only change explicit ELF pins in the six readers, never historical evidence.
    readers = {
        'bridge133': ('read129b.so',), 'gate103': ('expand89.so',),
        'history98': ('read93.so', 'read95.so'), 'live101': ('fetch100.so',),
        'link89': ('early2.so', 'r64m49h2.so', 'read86.so', 'resident87.so'),
        'short105': ('active105.so',),
    }
    libraries = read(dest / manifest['native_build'])['libraries']
    for name, dependencies in readers.items():
        rel = OVERLAY + name + '.py'
        path = dest / rel
        text = path.read_bytes()
        for library in dependencies:
            old = libraries[library]['reference_sha256']
            if text.count(old.encode()) != 1:
                raise ValueError(f'{rel}: expected a single pin for {library}')
            text = text.replace(old.encode(), replacements[old].encode())
        path.write_bytes(text)
        files[rel] = sha(path)
    config = read(dest / PROFILE)
    mapping = read(dest / 'kvserve/FILE_MAP.json')['pd_fp8_128k']
    if mapping.keys() != config['runtime'].keys():
        raise ValueError('FP8 runtime map mismatch')
    config['runtime'] = {key: files[rel] for key, rel in mapping.items()}
    write(dest / PROFILE, config)
    files[PROFILE] = sha(dest / PROFILE)
    for section, field in [('pd_tp2_1214', 'receiver'), ('store_cache_nd', 'sha256'),
                           ('ssd_split_1214', 'sha256'), ('store_fp8_1214', 'binary')]:
        manifest[section][field] = replacements[manifest[section][field]]


def prepare(output, quality_only):
    if output == ROOT or ROOT in output.parents or output.exists():
        raise ValueError('Choose a new output directory outside the source tree')
    manifest = read(ROOT / 'MANIFEST.json')
    if 'native_build' not in manifest:
        raise ValueError('Run the builder in the source checkout, not in a prepared runtime')
    plan = read(ROOT / manifest['native_build'])
    libraries = plan['libraries']
    if quality_only:
        libraries = {'lc.so': libraries['lc.so']}
    elif sysconfig.get_config_var('EXT_SUFFIX') != '.cpython-310-x86_64-linux-gnu.so':
        raise RuntimeError('Use the pinned x86_64 Linux CPython 3.10 image for the Store extension')
    if not shutil.which('hipcc') or not shutil.which('nm'):
        raise RuntimeError('Add DTK hipcc and binutils nm to PATH in the build image')
    source_hash = sha(ROOT / 'MANIFEST.json')
    verify = [sys.executable, '-B', ROOT / 'benchmarks/verify_package.py']
    subprocess.run(verify, check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.kvserve-') as tmp:
        scratch = Path(tmp)
        dest = scratch / 'delivery'
        copy_sources(dest, manifest, quality_only)
        replacements = {}
        built = {}
        for artifact, spec in build(scratch, libraries):
            digest = sha(artifact)
            replacements[spec['reference_sha256']] = digest
            for rel in spec['paths']:
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(artifact, target)
                built[rel] = digest
        subprocess.run(verify, check=True)
        if source_hash != sha(ROOT / 'MANIFEST.json'):
            raise ValueError('Source manifest changed during build')
        sums = dest / QUALITY / 'SHA256SUMS'
        with sums.open('a', encoding='utf-8') as fp:
            fp.write(built[QUALITY + '/src/lc.so'] + '  src/lc.so\n')
        subprocess.run(['sha256sum', '--check', '--quiet', 'SHA256SUMS'], cwd=sums.parent, check=True)
        receipt = dict(source_manifest_sha256=source_hash, gpu_validation='NOT_RUN', binaries=built)
        if quality_only:
            write(sums.parent / 'NATIVE_BUILD.json', receipt)
            delivery = sums.parent
        else:
            manifest['files'].update(built)
            manifest['files'][QUALITY + '/SHA256SUMS'] = sha(sums)
            bind_runtime(dest, manifest, replacements)
            del manifest['native_build']
            manifest['local_build'] = receipt
            write(dest / 'MANIFEST.json', manifest)
            subprocess.run([sys.executable, '-B', dest / 'benchmarks/verify_package.py'], check=True)
            delivery = dest
        if output.exists():
            raise FileExistsError(output)
        delivery.rename(output)
    print(f'Built {len(libraries)} libraries for {len(built)} paths in {output}. GPU validation not run.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New runtime directory outside this checkout')
    parser.add_argument('--quality-only', action='store_true', help='Prepare just the standalone quality-evaluation directory')
    args = parser.parse_args()
    prepare(args.output.resolve(), args.quality_only)
