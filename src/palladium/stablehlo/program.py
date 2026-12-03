"""What a compiled program is: buffer slots and the steps that fill them."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np

from palladium._runtime import MATH_MODES

SAFE, RELAXED, FAST = (MATH_MODES[mode] for mode in ("safe", "relaxed", "fast"))


class UnsupportedProgram(Exception):
    """The program uses an op or dtype the Metal compiler does not handle yet."""


@dataclasses.dataclass(frozen=True)
class Slot:
    """A buffer of the program: a parameter, an output it computes, or a constant."""

    kind: Literal["parameter", "fresh", "constant"]
    dtype: np.dtype
    shape: tuple[int, ...]
    data: bytes | None = None


@dataclasses.dataclass(frozen=True)
class Launch:
    """One kernel over `grid` threads, its buffers bound to `slots` in order.

    `offsets`, when given, are the byte offsets of each binding (default 0).
    """

    source: str
    function: str
    slots: tuple[int, ...]
    grid: int | tuple[int, int, int]
    threadgroup: int | tuple[int, int, int] = 0  # threads, or 0: the pipeline chooses
    math_mode: int = FAST  # a runtime math mode: SAFE, RELAXED or FAST
    offsets: tuple[int, ...] = ()


@dataclasses.dataclass(frozen=True)
class HostCall:
    """A function run on the host between launches, once the GPU has computed
    its inputs: Python callbacks, and ops without a kernel.

    `function` takes the input arrays and returns the result arrays; the
    first `inputs` of `slots` are its inputs, the others its results.
    `types` are the dtype and shape of each array: a slot may be bound at an
    offset into a longer buffer, or share storage of another shape.
    """

    function: Callable[..., Sequence[np.ndarray]]
    slots: tuple[int, ...]
    inputs: int
    types: tuple[tuple[np.dtype, tuple[int, ...]], ...]
    name: str = "host"
    offsets: tuple[int, ...] = ()  # the byte offset of each buffer (default 0)


@dataclasses.dataclass(frozen=True)
class Branch:
    """Skip `skip` steps (back, when negative) if the boolean scalar in
    `slot` is false; always, when `slot` is None. The host reads the value,
    so a conditional branch waits for the GPU."""

    slot: int | None
    skip: int


Step = Launch | HostCall | Branch


@dataclasses.dataclass(frozen=True)
class Program:
    """Buffer slots, the steps that fill them in order, and the output slots."""

    slots: list[Slot]
    steps: list[Step]
    outputs: list[int]
    aliases: tuple[tuple[int, int], ...] = ()  # parameter, output

    @property
    def launches(self) -> list[Launch]:
        """The kernel launches among the steps, in order."""
        return [step for step in self.steps if isinstance(step, Launch)]


# Slots in an arena start at multiples of this: the page size, which also
# aligns every element type.
ARENA_ALIGNMENT = 16384


def share_storage(program: Program, arena_limit: int = 1 << 62) -> Program:
    """`program` with its intermediate buffers placed in shared arenas.

    A fresh slot that is not an output lives from the first step that binds
    it to the last. Inside a loop the host drives, the steps repeat, so a
    slot bound anywhere in the loop lives for all of it. Each such slot gets a
    byte range of an arena, a fresh slot of bytes that the steps bind at the
    range's offset; ranges of slots whose lifetimes overlap are disjoint.
    That bounds the memory of an execution by its widest point instead of its
    length, whatever the sizes of its buffers.

    Slots are placed from the largest to the smallest, each at the lowest
    offset free during its lifetime. An arena holds at most `arena_limit`
    bytes, the longest buffer of the device; what does not fit goes to
    another. A slot a branch reads keeps a buffer of its own: the host reads
    it at its start.
    """
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    for k, step in enumerate(program.steps):
        slots = (
            ((step.slot,) if step.slot is not None else ())
            if isinstance(step, Branch)
            else step.slots
        )
        for s in slots:
            first.setdefault(s, k)
            last[s] = k
    loops = [
        (k + 1 + step.skip, k)
        for k, step in enumerate(program.steps)
        if isinstance(step, Branch) and step.skip < 0
    ]
    changed = True
    while changed:
        changed = False
        for start, end in loops:
            for s, begin in list(first.items()):
                if begin <= end and last[s] >= start and (begin > start or last[s] < end):
                    first[s], last[s] = min(begin, start), max(last[s], end)
                    changed = True
    outputs = set(program.outputs)
    flags = {step.slot for step in program.steps if isinstance(step, Branch)}

    def size(s: int) -> int:
        return math.prod(program.slots[s].shape) * program.slots[s].dtype.itemsize

    shared = [
        s
        for s in first
        if program.slots[s].kind == "fresh" and s not in outputs and s not in flags and size(s)
    ]
    if len(shared) < 2:
        return program
    # Largest first; equal sizes in program order, so the plan is stable.
    shared.sort(key=lambda s: (-size(s), first[s]))
    count = len(shared)
    begins = np.array([first[s] for s in shared])
    ends = np.array([last[s] for s in shared])
    lengths = [-(-size(s) // ARENA_ALIGNMENT) * ARENA_ALIGNMENT for s in shared]
    starts = np.zeros(count, np.int64)
    stops = np.zeros(count, np.int64)
    arenas = np.zeros(count, np.int64)
    arena_sizes: list[int] = []
    for k, length in enumerate(lengths):
        if length > arena_limit:
            raise UnsupportedProgram(
                f"metal: a buffer of {length} bytes exceeds the device's limit of {arena_limit}"
            )
        # The slots placed so far that are alive while this one is.
        alive = (ends[:k] >= begins[k]) & (begins[:k] <= ends[k])
        arena = 0
        while True:
            taken = alive & (arenas[:k] == arena)
            order = np.argsort(starts[:k][taken], kind="stable")
            low, high = starts[:k][taken][order], stops[:k][taken][order]
            # Before the first range, or after the first prefix of ranges
            # that leaves a gap long enough.
            offset = 0
            if len(low) and low[0] < length:
                reach = np.maximum.accumulate(high)
                gaps = np.append(low[1:], np.iinfo(np.int64).max) - reach
                offset = int(reach[np.argmax(gaps >= length)])
            if offset + length <= arena_limit:
                break
            arena += 1
        starts[k], stops[k], arenas[k] = offset, offset + length, arena
        if arena == len(arena_sizes):
            arena_sizes.append(0)
        arena_sizes[arena] = max(arena_sizes[arena], offset + length)
    # Renumber: the slots that stay, then the arenas.
    placed = dict(zip(shared, range(count), strict=True))
    kept = [s for s in range(len(program.slots)) if s not in placed]
    number = {s: k for k, s in enumerate(kept)}

    def slot_of(s: int) -> int:
        return len(kept) + int(arenas[placed[s]]) if s in placed else number[s]

    def rename(step: Step) -> Step:
        if isinstance(step, Branch):
            slot = None if step.slot is None else number[step.slot]
            return dataclasses.replace(step, slot=slot)
        offsets = step.offsets or (0,) * len(step.slots)
        offsets = tuple(
            o + (int(starts[placed[s]]) if s in placed else 0)
            for o, s in zip(offsets, step.slots, strict=True)
        )
        return dataclasses.replace(
            step,
            slots=tuple(slot_of(s) for s in step.slots),
            offsets=offsets if any(offsets) else (),
        )

    return dataclasses.replace(
        program,
        slots=[program.slots[s] for s in kept]
        + [Slot("fresh", np.dtype(np.uint8), (n,)) for n in arena_sizes],
        steps=[rename(step) for step in program.steps],
        outputs=[number[s] for s in program.outputs],
    )
