"""Shared record-buffer layout parsing for `device_print` and `device_assert`.

Both `tt.print` and `tt.assert` emit a tagged `key=value` block in the `.metal`
module (via `agpu/plan/RecordBuffer.h`). This module holds the common parser
and base accessor class so neither decoder duplicates the header protocol.
"""

import re as _re

COMMON_REQUIRED = (
    "headerWords",
    "headWord",
    "recordWords",
    "records",
    "bytes",
    "field.site",
    "field.pid",
    "field.tid",
    "sites",
)


def layout_line_regex(tag):
    return _re.compile(
        r"^\s*" + _re.escape(tag) + r"\s+([A-Za-z0-9_.]+)=(.*)$", _re.M)


def extract_layout_text(msl, line_re):
    """The layout block of an emitted module, or None if it has none."""
    lines = [m.group(0).strip() for m in line_re.finditer(msl)]
    return "\n".join(lines) if lines else None


def parse_layout_nums(text, line_re, required, extra_handler, label,
                      header_path):
    """Parse numeric schema entries and delegate tagged site keys."""
    if not text:
        return None
    nums = {}
    for key, value in line_re.findall(text):
        if not extra_handler(key, value):
            nums[key] = int(value)
    if not nums:
        return None
    missing = [k for k in required if k not in nums]
    if missing:
        raise RuntimeError(
            f"emitted {label} layout is missing {missing}; the emitter and "
            f"this decoder are out of sync (see {header_path})")
    return nums


class RecordLayout:
    """Base accessor for fixed-width device record buffers."""

    def __init__(self, nums):
        self._nums = nums

    @property
    def nbytes(self):
        return self._nums["bytes"]

    @property
    def capacity(self):
        return self._nums["records"]

    def head(self, words):
        return int(words[self._nums["headWord"]])

    def field(self, words, slot, name):
        base = (self._nums["headerWords"] + slot * self._nums["recordWords"] +
                self._nums["field." + name])
        return int(words[base])
