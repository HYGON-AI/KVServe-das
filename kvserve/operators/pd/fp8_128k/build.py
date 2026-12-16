#!/usr/bin/env python3
# Modified by Hygon Information Technology Co., Ltd., 2026.
"""Rebuild the FP8 TP8/DP8 additions in the pinned image, in an empty output directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess as sp
import tempfile

ROOT = Path(__file__).resolve().parent
OPS = ROOT.parents[1]
PKG = OPS.parent.parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def exported(p):
    txt = sp.check_output(['nm','-D','--defined-only',str(p)],text=True)
    return {r.split()[-1] for r in txt.splitlines() if r.split()}


def build(output, names, canonical):
    recipes = json.loads((ROOT / 'libraries.json').read_bytes())
    libs = names or sorted(recipes)
    if not set(libs) <= recipes.keys() or len(set(libs)) != len(libs):
        raise ValueError('Unknown or duplicate library')
    if PKG == output or PKG in output.parents:
        raise ValueError('Output must be outside the delivery tree')
    output.mkdir(parents=True, exist_ok=False)
    packet, lc = OPS/'pd/packet127/source', OPS/'lc67'
    report = {}
    for lib in libs:
        rec = recipes[lib]
        src = ROOT/'src'/rec['source']
        if not src.is_file() or sha(src) != rec['sha256']:
            raise ValueError('Wrong source: '+str(src))
        host = src.suffix == '.cpp'
        args = ['c++' if host else 'hipcc'] + rec['flags']
        if host:
            args += shlex.split(sp.check_output(['python3-config','--includes'], text=True))
        else:
            header_dir, lcdir = packet, lc
            if canonical:
                parent = Path('/src')
                if lib.startswith('libpd-wide') or lib == 'libpd-gdn-fused.so':
                    parent = Path('/source')
                if lib in ('libpd-direct-restore.so', 'libpd-lcwrite-restore.so'):
                    parent = Path('/work/source')
                lcdir = parent/'lc67'
                if not lcdir.samefile(lc):
                    raise ValueError('Mismatch between original and canonical source tree')
            args += ['-I'+str(p) for p in (header_dir, lcdir, lcdir/'include', lcdir/'lc-source')]
        dst = output/lib
        with tempfile.TemporaryDirectory(dir=output) as stage:
            tmp = Path(stage)/rec['unit']
            if canonical and host:
                tmp=Path('/work')/rec['source']
                if sha(tmp)!=rec['sha256']:
                    raise ValueError('Host translation unit mismatch')
            else:
                shutil.copyfile(src,tmp)
            with (output/(lib+'.log')).open('w') as log:
                code = sp.call(args + [str(tmp),'-o',str(dst)], stdout=log, stderr=sp.STDOUT)
        if code:
            report[lib] = {'compiler_rc':code}
            print('ERROR',lib,(output/(lib+'.log')).read_text(errors='replace')[-500:],flush=True)
        else:
            # The reference shared objects are not distributed in the source tree.
            names_blob = ('\n'.join(sorted(exported(dst))) + '\n').encode()
            matches = hashlib.sha256(names_blob).hexdigest() == rec['exports_sha256']
            digest = sha(dst)
            report[lib] = dict(compiler_rc=0, sha256=digest, byte_identical=digest == rec['elf_sha256'],
                               exports_match=matches)
            print('COMPILED', lib, 'byte_identical=', digest == rec['elf_sha256'], 'exports_match=', matches, flush=True)
        (output/'report.json').write_text(json.dumps(report,indent=2))
    if any(item.get('compiler_rc') or not item.get('exports_match') for item in report.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('names', nargs='*', help='Optional library file names, including .so')
    parser.add_argument('--canonical-includes', action='store_true',
                        help='Preserve historical absolute __FILE__ strings using the documented read-only aliases')
    args=parser.parse_args()
    build(args.output.resolve(), args.names, args.canonical_includes)
