#!/usr/bin/env python3
"""Run local package checks to report as a Gitea commit status."""

import os
import re
import sys
import json
import shutil
import hashlib
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import keyring


def configured_gitea_url(default_url):
    configured = subprocess.run(
        ["git", "config", "--get", "gitea.url"],
        capture_output=True,
        text=True,
        check=False,
    )

    return (
        os.getenv("GITEA_URL") or configured.stdout.strip() or default_url
    ).rstrip("/")


def gitea_configuration():
    remote = subprocess.check_output(
        ["git", "remote", "get-url", "origin"],
        text=True,
    ).strip()

    # supports two remote target formats:
    # + https://git.example.com/org/package.git
    # + git@git.example.com:org/package.git
    if "://" in remote:
        parsed = urlparse(remote)
        host = parsed.hostname
        path = parsed.path
        default_url = f"https://{parsed.netloc}"
    else:
        match = re.fullmatch(r"(?:[^@]+@)?([^:]+):(.+)", remote)
        if not match:
            raise RuntimeError(f"Unsupported Git remote: {remote}")
        host, path = match.groups()
        default_url = f"https://{host}"

    repo = path.strip("/").removesuffix(".git")
    if len(repo.split("/")) != 2:
        raise RuntimeError(f"Expected owner/repo in remote: {remote}")

    # optional overrides for SSH aliases or unusual URLs
    server = configured_gitea_url(default_url)
    repo = os.getenv("GITEA_REPO", repo)

    hostname = urlparse(server).hostname
    if not hostname:
        raise RuntimeError("Invalid Gitea server URL")

    token = keyring.get_password(hostname, "release-checks")
    if not token:
        raise RuntimeError(
            f"No release-checks token in keyring for {hostname}"
        )

    return server, repo, token


GITEA_URL, GITEA_REPO, GITEA_TOKEN = gitea_configuration()


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def run(*args):
    print(f"\n$ {' '.join(map(str, args))}", flush=True)
    subprocess.run(list(map(str, args)), check=True)


def report(sha, context, state, description):
    owner, repo = GITEA_REPO.split("/", 1)
    path = (
        f"/api/v1/repos/"
        f"{urllib.parse.quote(owner, safe='')}/"
        f"{urllib.parse.quote(repo, safe='')}/"
        f"statuses/{sha}"
    )
    payload = json.dumps(
        {
            "context": context,
            "state": state,
            "description": description,
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        GITEA_URL + path,
        data=payload,
        headers={
            "Authorization": f"token {GITEA_TOKEN}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "gitea-local-release-checks/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            print(f"Gitea status submitted: HTTP {response.status}")

    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(
            f"Gitea API error: HTTP {exc.code}\n"
            f"URL: {request.full_url}\n"
            f"Response: {body}",
            file=sys.stderr,
        )
        raise


def main():
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("Tracked files have uncommitted changes, commit/stash first.")

    sha = git("rev-parse", "HEAD")

    # only check for lockfiles at workspace roots
    workspace = Path(
        subprocess.check_output(
            ["uv", "workspace", "dir"],
            text=True,
        ).strip()
    )

    lock = workspace / "uv.lock"
    if not lock.is_file():
        sys.exit("Missing uv.lock")

    lock_hash = hashlib.sha256(lock.read_bytes()).hexdigest()[:12]

    output = Path("dist") / "checks" / sha
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    # announce check starts
    report(sha, "package / test (local)", "pending", "Tests running")
    report(sha, "package / build (local)", "pending", "Build queued")
    report(sha, "package / type (local)", "pending", "Type checking queued")

    # --- test suite ---
    tests_passed = False
    try:
        run(
            "uv",
            "run",
            "--extra",
            "test",
            "--locked",
            "pytest",
            "--pyargs",
            "test",
            "-v",
        )
        tests_passed = True
    except subprocess.CalledProcessError as exc:
        print(f"Tests failed: {exc}", file=sys.stderr)

    report(
        sha,
        "package / test (local)",
        "success" if tests_passed else "failure",
        (
            f"Tests passed | lock: {lock_hash}"
            if tests_passed
            else "Pytest failed"
        ),
    )

    # --- type checking ---
    ty_passed = False

    try:
        run(
            "uv",
            "run",
            "--extra",
            "test",
            "--locked",
            "ty",
            "check",
        )
        ty_passed = True

    except subprocess.CalledProcessError as exc:
        print(f"Type checking failed: {exc}", file=sys.stderr)

    report(
        sha,
        "package / type (local)",
        "success" if ty_passed else "failure",
        "Type checks passed" if ty_passed else "Type checks failed",
    )

    # --- build and artifact validation ---
    build_passed = False
    try:
        run("uv", "build", "--out-dir", output)

        wheels = sorted(output.glob("*.whl"))
        sdists = sorted(output.glob("*.tar.gz"))

        if not wheels or not sdists:
            raise RuntimeError("Expected both a wheel and source distribution")

        run(
            "uvx",
            "--from",
            "twine",
            "twine",
            "check",
            *wheels,
            *sdists,
        )
        build_passed = True

    except (subprocess.CalledProcessError, RuntimeError) as exc:
        print(f"Build failed: {exc}", file=sys.stderr)

    report(
        sha,
        "package / build (local)",
        "success" if build_passed else "failure",
        (
            "Wheel and sdist built, twine passed"
            if build_passed
            else "Build or artifact validation failed"
        ),
    )

    # provide overall exit status for any local conditioning on result
    if tests_passed and build_passed and ty_passed:
        print(f"\nPASS: {sha}")
        return 0

    print(f"\nFAIL: {sha}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
