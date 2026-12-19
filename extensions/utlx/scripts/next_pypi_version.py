"""Choose the next PyPI wheel version for a pinned Triton release."""

import argparse
import json
import re
from collections.abc import Iterable
from urllib.request import Request, urlopen
from uuid import uuid4

_RELEASE = re.compile(r"([0-9]+\.[0-9]+\.[0-9]+)(?:\.post([0-9]+))?")


def next_version(pin: str, latest: str, releases: Iterable[str]) -> str:
    """Use the pinned release itself if it is new, otherwise increment its post number.

    >>> next_version("3.9.0", "3.9.0.post8", ["3.9.0.post8"])
    '3.9.0.post9'
    >>> next_version("3.9.0", "3.9.0", ["3.9.0"])
    '3.9.0.post1'
    >>> next_version("3.9.0", "3.9.0.post8", ["3.9.0.post10", "3.8.0.post99"])
    '3.9.0.post11'
    >>> next_version("3.10.0", "3.9.0.post8", ["3.9.0.post8"])
    '3.10.0'
    >>> next_version("3.8.0", "3.9.0.post8", [])
    Traceback (most recent call last):
    ...
    ValueError: PyPI version 3.9.0.post8 is newer than pinned Triton 3.8.0
    """
    pinned = _RELEASE.fullmatch(pin)
    published = _RELEASE.fullmatch(latest)
    if not pinned or pinned[2] or not published:
        raise ValueError(
            f"Unexpected Triton or PyPI version: {pin!r}, {latest!r}")
    if tuple(map(int,
                 published[1].split("."))) > tuple(map(int, pin.split("."))):
        raise ValueError(
            f"PyPI version {latest} is newer than pinned Triton {pin}")

    # Consider all recorded releases, not just the latest one: a yanked
    # version may not be shown as latest, but PyPI won't let us reuse it.
    highest_post = -1
    for version in (*releases, latest):
        match = _RELEASE.fullmatch(version)
        if match and match[1] == pin:
            highest_post = max(highest_post, int(match[2] or "0"))
    return pin if highest_post < 0 else f"{pin}.post{highest_post + 1}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", choices=("triton-utlx", "triton-utlx-rocm"))
    parser.add_argument("pin")
    args = parser.parse_args()
    # Another queued workflow may have published just before this run started.
    request = Request(
        f"https://pypi.org/pypi/{args.project}/json?run={uuid4().hex}",
        headers={"Cache-Control": "no-cache"})
    with urlopen(request, timeout=30) as response:
        metadata = json.load(response)
    print(
        next_version(args.pin, metadata["info"]["version"],
                     metadata["releases"]))


if __name__ == "__main__":
    main()
