#!/usr/bin/env python3
"""Validate one reviewed format-patch and optionally publish a uTLX draft PR."""

import base64
import binascii
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

REPOSITORY = "triton-lang/triton-ext"
REMOTE = f"https://github.com/{REPOSITORY}.git"
SOURCE = "https://github.com/facebookexperimental/triton/commit/"
SHA = re.compile(r"[0-9a-f]{40}")
PATH = re.compile(rb"extensions/utlx/(?:[\w.-]+/)*[\w.-]+")
REGULAR_MODES = {b"000000", b"100644", b"100755"}
GIT = ("git", "-c", "core.hooksPath=/dev/null")
AUTH_GIT = (*GIT, "-c", "credential.helper=", "-c",
            "credential.helper=!gh auth git-credential")


class Refused(Exception):
    pass


def run(*args, data=None, env=None, allowed=(0, )):
    result = subprocess.run(args,
                            input=data,
                            capture_output=True,
                            check=False,
                            env=env)
    if result.returncode not in allowed:
        # Escape user-controlled patch text and keep it off the Actions command channel.
        detail = result.stderr.decode("utf-8", errors="replace").strip()[:500]
        raise Refused(
            f"{args[0]} failed (exit {result.returncode}): {detail!r}")
    return result


def text(result):
    return result.stdout.decode("utf-8").strip()


def stage(encoded, base):
    if not SHA.fullmatch(base) or text(run(*GIT, "rev-parse", "HEAD")) != base:
        raise Refused(
            "The reviewed base must be the workflow's main commit. Rebase and regenerate the patch."
        )
    if not 0 < len(encoded) <= 60000:
        raise Refused(
            "The base64 input must be nonempty and at most 60,000 characters.")
    try:
        mail = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise Refused("Expected a single-line base64 value.") from exc
    separators = list(
        re.finditer(rb"(?m)^From [a-f0-9]{40} Mon Sep 17 00:00:00 2001\r?$",
                    mail))
    if len(separators) != 1 or separators[0].start() != 0:
        raise Refused("Expected exactly one commit from git format-patch.")
    with tempfile.TemporaryDirectory() as temp:
        message_path = Path(temp) / "message"
        patch_path = Path(temp) / "patch"
        info = dict(
            line.split(": ", 1) for line in text(
                run(*GIT,
                    "mailinfo",
                    "-u",
                    "-b",
                    str(message_path),
                    str(patch_path),
                    data=mail)).splitlines() if ": " in line)
        author, email, subject, date = (info.get(key, "")
                                        for key in ("Author", "Email",
                                                    "Subject", "Date"))
        if not all((author, email, subject, date)) or len(subject) > 150:
            raise Refused(
                "The patch needs author identity, date, and a subject of at most 150 characters."
            )
        message = f"{subject}\n\n{message_path.read_text().rstrip()}\n"
        trailers = text(
            run(*GIT, "interpret-trailers", "--parse",
                data=message.encode())).splitlines()
        if f"Signed-off-by: {author} <{email}>" not in trailers:
            raise Refused(
                "The reviewed commit must carry its author's Signed-off-by trailer (git commit -s)."
            )
        run(*GIT, "diff", "--cached", "--quiet")
        run(*GIT, "apply", "--cached", "--whitespace=error-all",
            str(patch_path))

    # Inspect the actual staged result, not just names claimed in the patch header.
    changed = run(*GIT, "diff", "--cached", "--raw", "--no-renames",
                  "-z").stdout.rstrip(b"\0").split(b"\0")
    if len(changed) < 2 or len(changed) % 2:
        raise Refused("The patch does not stage any changes.")
    for entry, path in zip(changed[::2], changed[1::2]):
        old_mode, new_mode, *_ = entry.removeprefix(b":").split()
        if (not PATH.fullmatch(path)
                or any(part in {b".", b"..", b".git"}
                       for part in path.lower().split(b"/"))
                or old_mode not in REGULAR_MODES
                or new_mode not in REGULAR_MODES):
            raise Refused(
                "Only regular files under extensions/utlx/ may change.")
    stats = run(*GIT, "diff", "--cached", "--numstat", "--no-renames",
                "-z").stdout
    if any(row.startswith(b"-\t-\t") for row in stats.split(b"\0")):
        raise Refused("Binary patches are not accepted.")
    run(*GIT, "diff", "--cached", "--check")
    return text(run(*GIT, "write-tree")), subject, message, author, email, date


def summarize(value):
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a",
              encoding="utf-8") as stream:
        print(value, file=stream)


def publish(tree, subject, message, author, email, date, *, source, base,
            tests):
    branch = f"utlx-sync/{source}"
    head = f"refs/heads/{branch}"
    url_pattern = rf"https://github\.com/{re.escape(REPOSITORY)}/pull/[1-9][0-9]*"
    existing = text(
        run("gh", "api", "--method", "GET", f"repos/{REPOSITORY}/pulls", "-f",
            "state=all", "-f", f"head=triton-lang:{branch}", "-f", "base=main",
            "-f", "per_page=1", "--jq", ".[] | .html_url"))
    if existing:
        if not re.fullmatch(url_pattern, existing):
            raise Refused("GitHub returned an unexpected pull request URL.")
        summarize(f"Pull request already exists (left unchanged): {existing}")
        return

    current = text(
        run(*GIT, "ls-remote", "--exit-code", REMOTE, "refs/heads/main"))
    if current != f"{base}\trefs/heads/main":
        raise Refused(
            "main advanced after review. Rebase, retest, and regenerate the patch."
        )
    lookup = run(*GIT,
                 "ls-remote",
                 "--exit-code",
                 REMOTE,
                 head,
                 allowed=(0, 2))
    if lookup.returncode == 0:
        existing_sha, ref = text(lookup).split("\t")
        if ref != head or not SHA.fullmatch(existing_sha):
            raise Refused("Unexpected existing branch ref.")
        run(*GIT, "fetch", "--no-tags", "--depth=2", REMOTE, head)
        metadata = text(
            run(*GIT, "show", "-s", "--format=%H %T %P", "FETCH_HEAD"))
        if metadata != f"{existing_sha} {tree} {base}":
            raise Refused(
                "Existing branch has different content or ancestry; it was not changed."
            )
    else:
        identity = dict(
            os.environ,
            GIT_AUTHOR_NAME=author,
            GIT_AUTHOR_EMAIL=email,
            GIT_AUTHOR_DATE=date,
            GIT_COMMITTER_NAME="github-actions[bot]",
            GIT_COMMITTER_EMAIL=
            "41898282+github-actions[bot]@users.noreply.github.com")
        commit = text(
            run(*GIT,
                "commit-tree",
                tree,
                "-p",
                base,
                data=message.encode(),
                env=identity))
        # An empty expected value makes the lease creation-only, even if the branch races us.
        run(*AUTH_GIT, "push", f"--force-with-lease={head}:", REMOTE,
            f"{commit}:{head}")

    with tempfile.TemporaryDirectory() as temp:
        body = Path(temp) / "body.md"
        body.write_text(
            f"Port of {SOURCE}{source}\n\n"
            f"Reviewed `triton-ext` base: `{base}`.\n\n"
            "### Testing reported by the dispatcher\n\n"
            f"{tests}\n\nThis workflow checked the patch but did not run plugin tests.\n"
        )
        url = text(
            run("gh", "pr", "create", "--repo", REPOSITORY, "--draft",
                "--base", "main", "--head", branch, f"--title={subject}",
                "--body-file", str(body)))
    if not re.fullmatch(url_pattern, url):
        raise Refused(
            "GitHub returned an unexpected draft URL. Check the repository before retrying."
        )
    summarize(f"Opened draft pull request: {url}")


def main():
    mode, = sys.argv[1:]
    if mode not in {"check", "publish"}:
        raise Refused("Expected check or publish.")
    source, base, tests = (os.environ[key]
                           for key in ("TLX_SOURCE_SHA", "UTLX_BASE_SHA",
                                       "UTLX_TEST_SUMMARY"))
    if not SHA.fullmatch(source) or not 0 < len(tests.strip()) <= 2000:
        raise Refused(
            "Enter a full lower-case source SHA and a nonempty test summary (max 2,000 characters)."
        )
    result = stage(os.environ["UTLX_PATCH_B64"], base)
    if mode == "check":
        with open(os.environ["GITHUB_OUTPUT"], "a",
                  encoding="utf-8") as stream:
            print(f"tree={result[0]}", file=stream)
        summarize(
            f"Validated uTLX patch for `{source}` against reviewed base `{base}`. No GitHub refs written."
        )
    else:
        if result[0] != os.environ["UTLX_VALIDATED_TREE"]:
            raise Refused(
                "Patch does not match the tree from the validation job.")
        publish(*result, source=source, base=base, tests=tests)


if __name__ == "__main__":
    try:
        main()
    except Refused as exc:
        sys.exit(f"Draft publisher stopped: {exc}")
