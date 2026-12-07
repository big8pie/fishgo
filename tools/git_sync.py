"""Commit and push FishTrack updates to GitHub.

Usage:
    python tools/git_sync.py "commit message"

Authentication is provided by the WorkBuddy GitHub connector / git credential
manager. If no remote is configured yet, run once with an explicit URL:

    python tools/git_sync.py "init" --remote https://github.com/<user>/fishgo.git

After the remote is configured, every call commits all local changes and
pushes to origin/main.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(args, cwd=str(ROOT), text=True, capture_output=True)
    if check and result.returncode != 0:
        print(f"FAILED: {' '.join(args)}", file=sys.stderr)
        print(result.stderr or result.stdout, file=sys.stderr)
        raise SystemExit(result.returncode)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("message", help="commit message")
    parser.add_argument("--remote", help="set origin remote URL first")
    parser.add_argument("--branch", default="main")
    opts = parser.parse_args()

    if opts.remote:
        existing = run(["git", "remote", "get-url", "origin"], check=False)
        if existing.returncode == 0:
            run(["git", "remote", "set-url", "origin", opts.remote])
        else:
            run(["git", "remote", "add", "origin", opts.remote])
        print(f"origin set to {opts.remote}")

    # Ensure we are on the requested branch
    current = run(["git", "rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
    if current != opts.branch:
        run(["git", "branch", "-M", opts.branch])

    status = run(["git", "status", "--porcelain"]).stdout.strip()
    if status:
        run(["git", "add", "-A"])
        run(["git", "commit", "-m", opts.message])
        print("Changes committed.")
    else:
        print("No local changes to commit.")

    remote = run(["git", "remote", "get-url", "origin"], check=False)
    if remote.returncode != 0:
        print("No 'origin' remote configured. Use --remote <url> once, then rerun.", file=sys.stderr)
        return 2

    push = run(["git", "push", "-u", "origin", opts.branch], check=False)
    if push.returncode != 0:
        print("Push failed:", file=sys.stderr)
        print(push.stderr or push.stdout, file=sys.stderr)
        return push.returncode
    print(f"Pushed to origin/{opts.branch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
