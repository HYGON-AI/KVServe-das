# SPDX-License-Identifier: Apache-2.0

"""Static checks for native release artifacts."""
import gzip
import hashlib
import io
import ipaddress
import re
import subprocess
import tarfile
from pathlib import Path
from urllib.parse import urlsplit


LEGACY_URL_SHA256 = 'c53609f2e944bc27178802b21cee8cd474b4e66b65b6d81ad6faa647fe78c777'
URL = re.compile(rb'https?://[^\x00-\x20()<>"\x7f-\xff]+')
SHA256 = re.compile(r'[0-9a-f]{64}')
SHARED_LIBRARY = re.compile(r'\.so(?:\.\d+)*$')


def blocked_url_count(data, *, private_hosts=False):
    """Scan the entire byte stream, including embedded device ELF objects."""
    count = 0
    for match in URL.finditer(data):
        value = match.group()
        if hashlib.sha256(value).hexdigest() == LEGACY_URL_SHA256:
            count += 1
            continue
        if private_hosts:
            try:
                host = urlsplit(value.decode('ascii')).hostname
            except ValueError:
                continue
            if not host:
                continue
            try:
                private = not ipaddress.ip_address(host).is_global
            except ValueError:
                private = host == 'localhost' or host.endswith(('.internal', '.lan', '.local', '.corp'))
            count += int(private)
    return count


def check_native(path, data):
    if (not data.startswith(b'\x7fELF\x02\x01') or len(data) < 64
            or data[16:20] != b'\x03\x00\x3e\x00'):
        raise ValueError(f'{path}: expected an x86-64 ELF shared library')
    count = blocked_url_count(data, private_hosts=True)
    if count:
        raise ValueError(f'{path}: {count} restricted URL occurrence(s) in native artifact')


def is_library(name):
    return bool(SHARED_LIBRARY.search(Path(name).name))


def check_release_bytes(name, data):
    if data.startswith(b'\x7fELF') or is_library(name):
        check_native(name, data)
        return
    if name.endswith(('.tar', '.tar.gz', '.tgz')):
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:*') as archive:
            for member in archive:
                if blocked_url_count(member.name.encode()) or blocked_url_count(member.linkname.encode()):
                    raise ValueError(f'{name}: restricted URL in an archive header')
                if member.isfile():
                    with archive.extractfile(member) as stream:
                        check_release_bytes(f'{name}/{member.name}', stream.read())
        return
    if name.endswith('.gz'):
        data = gzip.decompress(data)
    count = blocked_url_count(data)
    if count:
        raise ValueError(f'{name}: {count} occurrence(s) of a withdrawn URL')


def check_exports(path, required):
    listing = subprocess.check_output(['nm', '-D', '--defined-only', path], text=True)
    names = {line.split()[-1] for line in listing.splitlines() if line.strip()}
    missing = set(required) - names
    if missing:
        raise ValueError(f'{path}: missing exports {sorted(missing)}')
