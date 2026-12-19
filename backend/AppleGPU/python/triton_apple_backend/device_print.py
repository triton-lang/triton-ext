"""Reads the buffer `tl.device_print` writes and prints it to stdout. Record
layout comes from the ``AGPU-PRINT-LAYOUT`` block the emitter
(agpu/plan/PrintPlan.h) puts in the .metal module; the block's presence also
says whether a kernel prints.
"""

import struct as _struct

from .debug_layout import (
    COMMON_REQUIRED,
    RecordLayout,
    extract_layout_text,
    layout_line_regex,
    parse_layout_nums,
)

_TAG = "AGPU-PRINT-LAYOUT"
_LINE = layout_line_regex(_TAG)

_REQUIRED = COMMON_REQUIRED + (
    "field.index",
    "field.type",
    "field.value",
    "field.operand",
    "type.sint",
    "type.uint",
    "type.float",
)


class PrintLayout(RecordLayout):
    """How to read one kernel's print buffer, as the emitter described it."""

    def __init__(self, nums, prefixes, hexflags, nops):
        super().__init__(nums)
        self.prefixes = prefixes
        self.hexflags = hexflags
        self.nops = nops

    def type_name(self, code):
        for name in ("sint", "uint", "float"):
            if code == self._nums["type." + name]:
                return name
        return "uint"


def extract_print_layout_text(msl):
    """The layout block of an emitted module, or None if it has none."""
    return extract_layout_text(msl, _LINE)


def parse_print_layout(text):
    """Turn a layout block back into something that can decode a buffer."""
    prefixes, hexflags, nops = {}, {}, {}

    def _extra(key, value):
        if key.startswith("site."):
            _, idx, base = key.split(".", 2)
            prefixes[int(idx)] = value
            hexflags[int(idx)] = base == "hex"
            return True
        if key.startswith("nops."):
            nops[int(key.split(".", 1)[1])] = int(value)
            return True
        return False

    nums = parse_layout_nums(text, _LINE, _REQUIRED, _extra, "print",
                             "agpu/plan/PrintPlan.h")
    return None if nums is None else PrintLayout(nums, prefixes, hexflags,
                                                 nops)


def _format_value(raw, kind, as_hex):
    """One value, from its 32-bit word and the type code beside it. Floats
    travel as bits; converting on the device would round.
    """
    raw = int(raw)
    if kind == "float":
        value = _struct.unpack("<f", _struct.pack("<I", raw))[0]
        return f"0x{raw:08x}" if as_hex else repr(value)
    if kind == "sint":
        value = raw - (1 << 32) if raw >= (1 << 31) else raw
        return f"0x{raw:08x}" if as_hex else str(value)
    return f"0x{raw:08x}" if as_hex else str(raw)


def _decode(layout, words):
    """The records the buffer holds, in the order the kernel wrote them."""
    attempted = layout.head(words)
    stored = min(attempted, layout.capacity)
    out = []
    for slot in range(stored):
        site = layout.field(words, slot, "site")
        out.append((
            site,
            layout.field(words, slot, "pid"),
            layout.field(words, slot, "tid"),
            layout.field(words, slot, "index"),
            layout.type_name(layout.field(words, slot, "type")),
            layout.field(words, slot, "value"),
            layout.field(words, slot, "operand"),
        ))
    return out, attempted, stored


def format_records(layout, words, grid=None):
    """The lines a user sees: `pid (X, Y, Z) idx (N)prefix value`, matching
    Triton's PrintOpToLLVM lowering.

    Sorted and deduplicated on (site, operand, pid, index, value): a layout
    replicates values across threads, so duplicate records are dropped. A
    differing value at the same key is kept.
    """
    records, attempted, stored = _decode(layout, words)

    ordered = sorted((site, operand, pid, index, kind, raw)
                     for site, pid, _tid, index, kind, raw, operand in records)

    gx = grid[0] if grid and grid[0] > 0 else None
    gy = grid[1] if grid and len(grid) > 1 and grid[1] > 0 else 1

    seen = set()
    lines = []
    for key in ordered:
        if key in seen:
            continue
        seen.add(key)
        site, operand, pid, index, kind, raw = key
        prefix = layout.prefixes.get(site, "")
        value = _format_value(raw, kind, layout.hexflags.get(site, False))
        tag = f" (operand {operand})" if layout.nops.get(site, 1) > 1 else ""
        if gx is not None:
            px = pid % gx
            py = (pid // gx) % gy
            pz = pid // (gx * gy)
        else:
            px, py, pz = pid, 0, 0
        lines.append(
            f"pid ({px}, {py}, {pz}) idx ({index}){prefix}{tag}{value}")

    if attempted > stored:
        lines.append(
            f"[triton] device_print dropped {attempted - stored} of "
            f"{attempted} records: the print buffer holds {layout.capacity}")
    return lines
