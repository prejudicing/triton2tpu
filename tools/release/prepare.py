"""Prepare a source release worktree from an explicit tracked-file manifest.

Does not build, install, run acceptance, commit, or publish anything.
"""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def git(*args, cwd=ROOT, **kwargs):
    return subprocess.run(['git', *args], cwd=cwd, check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', default='main')
    parser.add_argument('--branch', required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    if git('status', '--porcelain', '--untracked-files=no', capture_output=True).stdout:
        parser.error('Commit tracked changes before preparing a source release')
    manifest = json.loads(git('show', f'{args.ref}:tools/release/files.json', capture_output=True).stdout)
    destination = args.destination.absolute()
    git('worktree', 'add', '-b', args.branch, str(destination), args.ref)
    files = git('ls-files', '-z', cwd=destination, capture_output=True).stdout.split(b'\0')
    kept = set(manifest['files'])
    removed = []
    for raw in files:
        if not raw:
            continue
        name = raw.decode()
        allowed = name in kept or any(name.startswith(d) for d in manifest['directories'])
        if not allowed or name in manifest['exclude']:
            removed.append(raw)
    if removed:
        git('rm', '-q', '--pathspec-from-file=-', '--pathspec-file-nul',
            cwd=destination, input=b'\0'.join(removed) + b'\0')
    # Read the overlay from the selected ref, not from the invoking checkout.
    overlay_prefix = manifest['overlay'].rstrip('/') + '/'
    paths = git('ls-tree', '-r', '--name-only', '-z', args.ref, '--', overlay_prefix,
                capture_output=True).stdout.split(b'\0')
    for raw in paths:
        if not raw:
            continue
        name = raw.decode()
        target = destination / name.removeprefix(overlay_prefix)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(git('show', f'{args.ref}:{name}', capture_output=True).stdout)
    print(f'Prepared {args.branch}: {destination}')
    print('Build/install/runtime acceptance remains manual; changes are not committed or pushed.')


if __name__ == '__main__':
    main()
