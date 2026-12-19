"""Reads the buffer a failed `tl.device_assert` writes and raises. Record
layout comes from the ``AGPU-ASSERT-LAYOUT`` block the emitter
(agpu/plan/AssertPlan.h) puts in the .metal module; the block's presence also
says whether a kernel asserts.

As on CUDA, a failure surfaces later, not at the launch: reading the buffer
right after the launch would stall the queue on every kernel that indexes
indirectly. It surfaces at the next synchronize, or at the next launch once the
failing kernel has finished when the buffer is host-visible shared memory.
"""

import threading as _threading

from .debug_layout import (
    COMMON_REQUIRED,
    RecordLayout,
    extract_layout_text,
    layout_line_regex,
    parse_layout_nums,
)

_TAG = "AGPU-ASSERT-LAYOUT"
_LINE = layout_line_regex(_TAG)
_REQUIRED = COMMON_REQUIRED


class DeviceAssertError(RuntimeError):
    """A `tl.device_assert` failed on the device."""


class AssertLayout(RecordLayout):
    """How to read one kernel's assert buffer, as the emitter described it."""

    def __init__(self, nums, messages, wheres):
        super().__init__(nums)
        self.messages = messages
        self.wheres = wheres


def extract_assert_layout_text(msl):
    """The layout block of an emitted module, or None if it has none."""
    return extract_layout_text(msl, _LINE)


def parse_assert_layout(text):
    """Turn a layout block back into something that can decode a buffer."""
    messages, wheres = {}, {}

    def _extra(key, value):
        if key.startswith("msg."):
            messages[int(key[4:])] = value
            return True
        if key.startswith("where."):
            wheres[int(key[6:])] = value
            return True
        return False

    nums = parse_layout_nums(text, _LINE, _REQUIRED, _extra, "assert",
                             "agpu/plan/AssertPlan.h")
    return None if nums is None else AssertLayout(nums, messages, wheres)


_pending = {}
_pending_lock = _threading.Lock()


def defer(key, layout, buffer):
    """Check `buffer` at the next synchronize."""
    with _pending_lock:
        _pending[key] = (layout, buffer)


def _clear(rt, buffer):
    words = rt.peek_u32(buffer)
    if words is None:
        rt.clear_cache(buffer)
    else:
        words[:] = 0


def check_landed(rt):
    """Before a launch: raise for an earlier launch whose failure the host can
    already see, without waiting for the device on the fast (no-failure) path."""
    if not _pending:
        return
    with _pending_lock:
        items = list(_pending.items())
    for key, (layout, buffer) in items:
        words = rt.peek_u32(buffer)
        if words is None or layout.head(words) == 0:
            continue
        # Failure detected (slow error path): wait for the GPU to finish writing
        # site/pid/tid before reading and clearing the shared buffer.
        sync = getattr(rt, "synchronize", None)
        if sync is not None:
            sync()
        words = rt.peek_u32(buffer)
        if words is None:
            words = rt.as_u32(buffer)
        snap = words.copy()
        with _pending_lock:
            _pending.pop(key, None)
        _clear(rt, buffer)
        check(layout, snap)


def check_pending(rt):
    """After a synchronize: raise for the first launch whose assert failed."""
    with _pending_lock:
        if not _pending:
            return
        pending = list(_pending.values())
        _pending.clear()
    failed = None
    for layout, buffer in pending:
        words = rt.peek_u32(buffer)
        if words is None:
            words = rt.as_u32(buffer)
        if layout.head(words) == 0:
            continue
        if failed is None:
            failed = (layout, words.copy())
        _clear(rt, buffer)
    if failed is not None:
        check(*failed)


def check(layout, words):
    """Raise if any thread failed an assert. Returns None otherwise."""
    failures = layout.head(words)
    if failures == 0:
        return

    stored = min(failures, layout.capacity)
    # Slot 0 is whichever thread won the race to record.
    site = layout.field(words, 0, "site") if stored else 0
    pid = layout.field(words, 0, "pid") if stored else 0
    tid = layout.field(words, 0, "tid") if stored else 0

    message = layout.messages.get(site, "")
    where = layout.wheres.get(site, "unknown:0")
    summary = f"device assert failed: {message}" if message \
        else "device assert failed"

    detail = ""
    if failures > 1:
        detail = f"\n  {failures} threads failed; the first recorded is below"

    raise DeviceAssertError(
        f"{summary}{detail}\n"
        f"  at {where}\n"
        f"  pid ({pid}, 0, 0), thread {tid}\n"
        f"  kernel outputs are undefined after a failed assert")
