#!/bin/bash
# Modified by Hygon Information Technology Co., Ltd., 2026.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
name=sglang-0.5.18-dtk26041-sf_b075-461f8146292d.tar.gz
source_archive=${1:-${KVSERVE_IMAGE_ARCHIVE:-}}
if [[ ! -f "$here/$name" ]]; then
  : "${source_archive:?Pass the image archive path or set KVSERVE_IMAGE_ARCHIVE}"
  # Reuse the immutable archive on the same filesystem; otherwise copy it.
  ln -- "$source_archive" "$here/$name" 2>/dev/null || cp --reflink=auto --no-clobber -- "$source_archive" "$here/$name"
fi
(cd -- "$here" && sha256sum -c SHA256SUMS)
