# SPDX-License-Identifier: Apache-2.0

"""Prepare temporary device libraries for the pinned legacy DTK build image."""
from pathlib import Path
import re
import shlex
import subprocess

from native_artifacts import blocked_url_count


IDENT = re.compile(rb'^!llvm\.ident[ \t]*=[ \t]*!\{([^\r\n]*)\}\r?\n', re.M)
VERSION = re.compile(rb'^!(\d+)[ \t]*=[ \t]*!\{!"clang version [^\r\n]*\}\r?\n', re.M)


def device_compiler(scratch):
    probe = scratch / 'probe.hip'
    probe.write_text('__global__ void probe() {}\n', encoding='utf-8')
    plan = subprocess.run(['hipcc', '--offload-arch=gfx936', '-###', '-c', probe],
                          capture_output=True, text=True, check=True).stderr
    for line in plan.splitlines():
        if not line.lstrip().startswith('"'):
            continue
        argv = shlex.split(line)
        if '-fcuda-is-device' not in argv:
            continue
        for arg in argv:
            if arg.endswith('/ocml.bc'):
                return argv[0], Path(arg).parent
    raise RuntimeError('Cannot locate the DTK device compiler and bitcode directory')


def clean_device_bitcode(scratch):
    compiler, original = device_compiler(scratch)
    flags = [compiler, '-target', 'amdgcn-amd-amdhsa', '-mcpu=gfx936', '-nogpulib',
             '-fno-ident', '-Wno-unused-command-line-argument',
             '-Xclang', '-disable-llvm-passes', '-x', 'ir', '-emit-llvm']
    dest = scratch / 'device-bitcode'
    dest.mkdir()
    for source in sorted(original.glob('*.bc')):
        output = dest / source.name
        ir = subprocess.check_output([*flags, '-S', source, '-o', '-'])
        if not blocked_url_count(ir):
            output.symlink_to(source)
            continue
        ident = IDENT.search(ir)
        if ident is None:
            raise ValueError(f'{source.name}: restricted address outside supported LLVM version metadata')
        version_ids = set(re.findall(rb'!(\d+)', ident[1]))

        def remove_version(match):
            return b'' if match[1] in version_ids else match[0]

        cleaned = VERSION.sub(remove_version, IDENT.sub(b'', ir, count=1))
        if blocked_url_count(cleaned):
            raise ValueError(f'{source.name}: restricted address outside supported LLVM version metadata')
        subprocess.run([*flags, '-c', '-', '-o', output], input=cleaned, check=True)
        rebuilt = subprocess.check_output([*flags, '-S', output, '-o', '-'])
        if blocked_url_count(rebuilt):
            raise ValueError(f'{source.name}: restricted address in regenerated bitcode')
    return dest
