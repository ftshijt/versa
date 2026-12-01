#!/usr/bin/env bash
set -euo pipefail

python_bin="${PYTHON:-python}"
checkout="${1:-versa_cache/vox-profile-release}"
revision="f4c9de5992c46362e0e7f027c9bff51e1c6ac8a2"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -e "$checkout" ]]; then
    if [[ "$(git -C "$checkout" rev-parse --show-toplevel 2>/dev/null || true)" != "$(cd "$checkout" && pwd -P)" ]] ||
       [[ "$(git -C "$checkout" rev-parse HEAD 2>/dev/null || true)" != "$revision" ]]; then
        printf 'Use a new checkout path or a Vox-Profile checkout at %s: %s\n' "$revision" "$checkout" >&2
        exit 1
    fi
else
    mkdir -p "$(dirname "$checkout")"
    staging="$(mktemp -d "${checkout}.XXXXXX")"
    trap 'rm -rf "$staging"' EXIT
    git clone --no-checkout https://github.com/tiantiaf0627/vox-profile-release.git "$staging"
    git -C "$staging" checkout --detach "$revision"
    "$python_bin" -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' "$staging" "$checkout"
fi

"$python_bin" -m pip install "${repo_root}[vox_profile]"
