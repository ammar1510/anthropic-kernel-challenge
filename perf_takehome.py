"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


# =============================================================================
# IR (Intermediate Representation) - Similar to tinygrad's UOp
# =============================================================================

@dataclass
class Op:
    """
    Represents an operation in the computation DAG.

    Similar to tinygrad's UOp - each Op has references to its input Ops,
    forming an explicit dependency graph.
    """
    op_type: str                          # "add", "xor", "vload", "vbroadcast", etc.
    srcs: tuple[Op, ...] = ()             # Input operations (forms the DAG)
    args: tuple = ()                      # Constants, immediates, debug keys, etc.
    dtype_count: int = 1                  # 1 for scalar, 8 for vector
    batch_id: Optional[int] = None        # Which batch this belongs to (None = shared)

    # Set by scheduler
    _id: int = field(default=-1, compare=False, repr=False)

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other


def is_broadcast(op: Op) -> bool:
    """Check if a VECTORIZE op is a broadcast (all sources are the same)."""
    return op.op_type == "vectorize" and len(set(op.srcs)) == 1


# =============================================================================
# VLIWPacker - Scheduler with dependency tracking
# =============================================================================

@dataclass
class ScheduledOp:
    """Wraps an Op for scheduling. Allows demotion with element ranges."""
    op: Op
    engine: str
    elements: Optional[tuple[int, int]] = None  # None = all, (0,4) = lo, (4,8) = hi


class VLIWPacker:
    """
    Pack Ops into VLIW bundles using list scheduling.

    Key optimizations:
    1. Linear batch offset - staggers batches to overlap load/compute phases
    2. Opportunistic demotion - when VALU is full (6 ops), demote vector ops to ALU as 8 scalar ops
    """
    # Ops that can be demoted from VALU to ALU (have scalar equivalents)
    demotable_ops = {"xor", "and", "or", "shl", "shr", "add", "sub", "mul"}

    def __init__(self, ops: list[Op]):
        self.ops = ops
        self.n = len(ops)
        self.op_to_idx = {op: i for i, op in enumerate(ops)}

        # deps[i] = set of op indices that must complete before op i can run
        self.deps = self._build_deps()

        # depth[i] = longest chain of deps leading to op i (critical path depth)
        self.depth = self._compute_depth()

        # Assign batch IDs and compute stagger offsets
        self.batch_ids, self.offsets = self._assign_batches()

    def _build_deps(self) -> list[set[int]]:
        """Build dependency graph from Op sources."""
        deps: list[set[int]] = [set() for _ in range(self.n)]
        for i, op in enumerate(self.ops):
            for src in op.srcs:
                if src in self.op_to_idx:
                    deps[i].add(self.op_to_idx[src])
        return deps

    def _compute_depth(self) -> list[int]:
        """Compute critical path depth for each op (used for priority)."""
        depth = [0] * self.n
        for i in range(self.n):
            if self.deps[i]:
                depth[i] = 1 + max(depth[d] for d in self.deps[i])
        return depth

    def _assign_batches(self) -> tuple[list[Optional[int]], dict]:
        """Assign batch IDs using manual tagging from Op creation."""
        # Use the batch_id that was set when creating each Op
        batch_ids: list[Optional[int]] = [op.batch_id for op in self.ops]

        # Count unique batches
        unique_batches = set(bid for bid in batch_ids if bid is not None)
        batch_count = len(unique_batches) if unique_batches else 1

        # Stagger batches evenly across the schedule
        schedule_length = max(self.depth) + 1 if self.depth else 1
        spacing = schedule_length // batch_count if batch_count > 0 else 1

        # Create offset map
        sorted_batches = sorted(unique_batches) if unique_batches else []
        offsets = {bid: (idx * spacing) % schedule_length
                   for idx, bid in enumerate(sorted_batches)}
        offsets[None] = 0  # Shared ops get offset 0

        return batch_ids, offsets

    def _priority(self, i: int) -> int:
        """Scheduling priority: lower = scheduled earlier."""
        bid = self.batch_ids[i]
        return self.depth[i] + self.offsets.get(bid, 0)

    @staticmethod
    def _engine(op: Op) -> str:
        """Return the primary engine for an Op."""
        match op.op_type:
            case "const" | "load" | "vload": return "load"
            case "store" | "vstore": return "store"
            case "vectorize":
                return "valu" if is_broadcast(op) else "alu"
            case "multiply_add": return "valu" if op.dtype_count == 8 else "alu"
            case "vselect" | "select" | "halt" | "pause": return "flow"
            case "sink": return "flow"
            case "gep" | "noop": return "none"  # pseudo-ops, no instruction emitted
            case "debug": return "debug"
            case "vbroadcast": return "valu"
            case _ if op.dtype_count > 1: return "valu"
            case _: return "alu"

    @staticmethod
    def _slot_count(op: Op, engine: str) -> int:
        """How many slots does this Op use in the given engine?"""
        if op.op_type == "vectorize" and not is_broadcast(op):
            return len({id(s) for s in op.srcs})  # one move per unique source
        if engine == "alu" and op.dtype_count == 8:
            return 8  # demoted vector op costs 8 slots
        return 1

    def pack(self) -> list[list[ScheduledOp]]:
        """Pack Ops into VLIW bundles using list scheduling."""
        bundles: list[list[ScheduledOp]] = []
        scheduled = [False] * self.n
        remaining = self.n
        pending_split: Optional[tuple[int, int]] = None  # (op_idx, bundle_idx where lo was emitted)

        # Track remaining dependencies per op for faster ready check
        dep_count = [len(self.deps[i]) for i in range(self.n)]
        # Reverse dependency map: which ops depend on me?
        rdeps: list[list[int]] = [[] for _ in range(self.n)]
        for i in range(self.n):
            for d in self.deps[i]:
                rdeps[d].append(i)

        while remaining > 0:
            # Find ready ops (those with no remaining dependencies)
            ready = [i for i in range(self.n) if not scheduled[i] and dep_count[i] == 0]

            if pending_split is not None:
                ready = [i for i in ready if i != pending_split[0]]

            if not ready and pending_split is None:
                raise RuntimeError("Deadlock in Op scheduling")

            bundle: list[ScheduledOp] = []
            slots_used = {k: 0 for k in SLOT_LIMITS}
            scheduled_this_bundle: list[int] = []

            # Complete any pending split demotion FIRST (hi half)
            if pending_split is not None:
                split_idx, _ = pending_split
                bundle.append(ScheduledOp(self.ops[split_idx], "alu", (4, 8)))
                slots_used["alu"] += 4
                scheduled_this_bundle.append(split_idx)
                pending_split = None

            # Group ready ops by engine and sort by priority
            ready_by_engine: dict[str, list[int]] = {k: [] for k in [*SLOT_LIMITS.keys(), "none"]}
            for i in ready:
                ready_by_engine[self._engine(self.ops[i])].append(i)
            for eng in ready_by_engine:
                ready_by_engine[eng].sort(key=self._priority)

            # Pick ops for each engine
            for eng in ["load", "valu", "alu", "store", "flow", "debug"]:
                for i in ready_by_engine[eng][:]:
                    slots = self._slot_count(self.ops[i], eng)
                    if slots_used[eng] + slots <= SLOT_LIMITS[eng]:
                        bundle.append(ScheduledOp(self.ops[i], eng, None))
                        slots_used[eng] += slots
                        scheduled_this_bundle.append(i)
                        ready_by_engine[eng].remove(i)

            # Handle pseudo-ops (no instruction emitted)
            for i in ready_by_engine["none"][:]:
                bundle.append(ScheduledOp(self.ops[i], "none", None))
                scheduled_this_bundle.append(i)

            # Opportunistic demotion: move VALU ops to spare ALU slots
            alu_spare = SLOT_LIMITS["alu"] - slots_used["alu"]
            for i in ready_by_engine["valu"][:]:
                op = self.ops[i]
                if op.op_type not in self.demotable_ops or op.dtype_count != 8:
                    continue

                if alu_spare >= 8:  # Full demotion
                    bundle.append(ScheduledOp(op, "alu", (0, 8)))
                    slots_used["alu"] += 8
                    alu_spare -= 8
                    scheduled_this_bundle.append(i)
                    ready_by_engine["valu"].remove(i)
                elif alu_spare >= 4 and pending_split is None:  # Split demotion
                    bundle.append(ScheduledOp(op, "alu", (0, 4)))
                    slots_used["alu"] += 4
                    alu_spare -= 4
                    ready_by_engine["valu"].remove(i)
                    pending_split = (i, len(bundles))
                    break

            # Mark scheduled and update dependency counts
            for i in scheduled_this_bundle:
                scheduled[i] = True
                remaining -= 1
                # Decrement dep count for ops that depend on this one
                for dependent in rdeps[i]:
                    dep_count[dependent] -= 1

            if bundle:
                bundles.append(bundle)

        return bundles


# =============================================================================
# RegisterAllocator - Linear scan register allocation
# =============================================================================

class RegisterAllocator:
    """Linear scan register allocator over scheduled bundles."""

    def __init__(self, bundles: list[list[ScheduledOp]]):
        self.r: dict[Op, int] = {}
        self.zero_reg = 0
        self._next_reg = 1
        self._free_scalar: list[int] = []
        self._free_vector: list[int] = []

        last_use = self._compute_last_use(bundles)
        self._assign(bundles, last_use)

    def __getitem__(self, op: Op) -> int:
        return self.r[op]

    @property
    def total(self) -> int:
        return self._next_reg

    def _compute_last_use(self, bundles: list[list[ScheduledOp]]) -> dict[Op, int]:
        """For each Op, find the last bundle where it's read."""
        last_use: dict[Op, int] = {}
        for bi, bundle in enumerate(bundles):
            for sop in bundle:
                for src in sop.op.srcs:
                    # GEP aliases into parent, track parent's lifetime
                    target = src.srcs[0] if src.op_type == "gep" else src
                    last_use[target] = bi
        return last_use

    def _alloc(self, op: Op):
        if op.dtype_count == 8:
            self.r[op] = self._free_vector.pop() if self._free_vector else self._bump(8)
        else:
            self.r[op] = self._free_scalar.pop() if self._free_scalar else self._bump(1)

    def _bump(self, size: int) -> int:
        reg = self._next_reg
        self._next_reg += size
        return reg

    def _free(self, op: Op):
        if op.op_type in ("store", "vstore", "sink", "debug", "halt", "pause"):
            return  # These don't produce values
        free_list = self._free_vector if op.dtype_count == 8 else self._free_scalar
        if op in self.r and self.r[op] not in free_list:
            free_list.append(self.r[op])

    def _assign(self, bundles: list[list[ScheduledOp]], last_use: dict[Op, int]):
        """Linear scan: allocate outputs, free after last use."""
        for bi, bundle in enumerate(bundles):
            # Allocate outputs (GEPs need parent first, so separate loop)
            for sop in bundle:
                op = sop.op
                if op.op_type in ("store", "vstore", "sink", "debug", "halt", "pause", "gep"):
                    continue
                if op in self.r:
                    continue
                self._alloc(op)

            # Set GEP aliases, then free
            for sop in bundle:
                if sop.op.op_type == "gep":
                    parent = sop.op.srcs[0]
                    offset = sop.op.args[0]
                    self.r[sop.op] = self.r[parent] + offset

                for src in sop.op.srcs:
                    target = src.srcs[0] if src.op_type == "gep" else src
                    if last_use.get(target) == bi and target in self.r:
                        self._free(target)


# =============================================================================
# Renderer - Convert scheduled Ops to instruction tuples
# =============================================================================

OP_CODES = {
    "add": "+", "sub": "-", "mul": "*", "div": "//",
    "xor": "^", "and": "&", "or": "|",
    "shl": "<<", "shr": ">>",
    "lt": "<", "eq": "==",
}


class Renderer:
    """Convert scheduled Ops to instruction dictionaries."""

    def __init__(self, bundles: list[list[ScheduledOp]], alloc: RegisterAllocator):
        self.bundles = bundles
        self.alloc = alloc

    def render(self) -> list[dict[str, list]]:
        """Render bundles to instruction list."""
        # First instruction: load zero constant
        instrs: list[dict[str, list]] = [{"load": [("const", self.alloc.zero_reg, 0)]}]

        for bundle in self.bundles:
            ops: dict[str, list] = {}

            def emit(engine: str, *args):
                ops.setdefault(engine, []).append(args)

            for sop in bundle:
                op = sop.op

                match op.op_type:
                    case "sink":
                        emit("flow", "halt")

                    case "const":
                        emit("load", "const", self.alloc[op], op.args[0])

                    case "load":
                        emit("load", "load", self.alloc[op], self.alloc[op.srcs[0]])

                    case "vload":
                        emit("load", "vload", self.alloc[op], self.alloc[op.srcs[0]])

                    case "store":
                        emit("store", "store", self.alloc[op.srcs[0]], self.alloc[op.srcs[1]])

                    case "vstore":
                        emit("store", "vstore", self.alloc[op.srcs[0]], self.alloc[op.srcs[1]])

                    case "vbroadcast":
                        emit("valu", "vbroadcast", self.alloc[op], self.alloc[op.srcs[0]])

                    case "vectorize":
                        if is_broadcast(op):
                            emit("valu", "vbroadcast", self.alloc[op], self.alloc[op.srcs[0]])
                        else:
                            # Gather scalars into contiguous registers
                            for j, s in enumerate(op.srcs):
                                if self.alloc[s] != self.alloc[op] + j:
                                    emit("alu", "+", self.alloc[op] + j, self.alloc[s], self.alloc.zero_reg)

                    case "multiply_add":
                        emit("valu", "multiply_add", self.alloc[op],
                             self.alloc[op.srcs[0]], self.alloc[op.srcs[1]], self.alloc[op.srcs[2]])

                    case "select":
                        emit("flow", "select", self.alloc[op],
                             self.alloc[op.srcs[0]], self.alloc[op.srcs[1]], self.alloc[op.srcs[2]])

                    case "vselect":
                        emit("flow", "vselect", self.alloc[op],
                             self.alloc[op.srcs[0]], self.alloc[op.srcs[1]], self.alloc[op.srcs[2]])

                    case "halt":
                        emit("flow", "halt")

                    case "pause":
                        emit("flow", "pause")

                    case "debug":
                        # args[0] = debug command, args[1] = debug key
                        emit("debug", op.args[0], self.alloc[op.srcs[0]], op.args[1])

                    case "gep" | "noop":
                        pass  # pseudo-ops, no instruction

                    case _ if op.op_type in OP_CODES:
                        code = OP_CODES[op.op_type]
                        if sop.elements is not None:
                            # Demoted vector op: emit scalar ops
                            for i in range(sop.elements[0], sop.elements[1]):
                                emit("alu", code,
                                     self.alloc[op] + i,
                                     self.alloc[op.srcs[0]] + i,
                                     self.alloc[op.srcs[1]] + i)
                        elif sop.engine == "valu" or op.dtype_count == 1:
                            emit(sop.engine, code, self.alloc[op],
                                 self.alloc[op.srcs[0]], self.alloc[op.srcs[1]])
                        else:
                            raise NotImplementedError(f"unexpected engine {sop.engine} for {op.op_type}")

                    case _:
                        raise NotImplementedError(f"unhandled op {op.op_type}")

            if ops:
                instrs.append(ops)

        return instrs

    def analyze_utilization(self) -> dict:
        """Analyze slot utilization per engine."""
        instrs = self.render()

        stats = {eng: {"total_slots": 0, "max_slots": 0, "bundles_used": 0}
                 for eng in SLOT_LIMITS}

        for instr in instrs:
            for eng, slots in instr.items():
                if eng in stats:
                    count = len(slots)
                    stats[eng]["total_slots"] += count
                    stats[eng]["max_slots"] = max(stats[eng]["max_slots"], count)
                    stats[eng]["bundles_used"] += 1

        n_bundles = len(instrs)
        print(f"\n{'='*60}")
        print(f"SLOT UTILIZATION ANALYSIS ({n_bundles} bundles)")
        print(f"{'='*60}")
        print(f"{'Engine':<8} {'Limit':<6} {'Total':<8} {'Avg/Bndl':<10} {'Max':<6} {'Bundles':<8} {'Util%':<8}")
        print(f"{'-'*60}")

        for eng, limit in SLOT_LIMITS.items():
            s = stats[eng]
            avg = s["total_slots"] / n_bundles if n_bundles > 0 else 0
            util = (avg / limit * 100) if limit > 0 else 0
            print(f"{eng:<8} {limit:<6} {s['total_slots']:<8} {avg:<10.2f} {s['max_slots']:<6} {s['bundles_used']:<8} {util:<.1f}%")

        # Theoretical minimum cycles based on bottleneck engine
        print(f"\n{'='*60}")
        print("BOTTLENECK ANALYSIS")
        print(f"{'='*60}")
        for eng, limit in SLOT_LIMITS.items():
            min_cycles = (stats[eng]["total_slots"] + limit - 1) // limit
            print(f"{eng}: {stats[eng]['total_slots']} slots / {limit} per cycle = {min_cycles} min cycles")

        # VALU slot histogram
        valu_hist = [0] * 7  # 0-6 slots
        for instr in instrs:
            valu_count = len(instr.get("valu", []))
            valu_hist[valu_count] += 1

        print(f"\n{'='*60}")
        print("VALU SLOTS PER BUNDLE HISTOGRAM")
        print(f"{'='*60}")
        for i, count in enumerate(valu_hist):
            bar = "█" * (count // 20)
            print(f"{i} slots: {count:4d} bundles {bar}")

        # Calculate wasted VALU slots
        wasted = sum((6 - i) * count for i, count in enumerate(valu_hist) if i < 6)
        print(f"\nWasted VALU slots (could have fit more): {wasted}")
        print(f"If perfectly packed: {stats['valu']['total_slots']} / 6 = {stats['valu']['total_slots'] // 6} bundles")

        # Show first few under-utilized bundles
        print(f"\n{'='*60}")
        print("FIRST 10 UNDER-UTILIZED BUNDLES (VALU < 6)")
        print(f"{'='*60}")
        under_utilized = [(i, instr) for i, instr in enumerate(instrs) if len(instr.get("valu", [])) < 6]
        for i, instr in under_utilized[:10]:
            valu_ops = instr.get("valu", [])
            other_engines = {k: len(v) for k, v in instr.items() if k != "valu"}
            print(f"Bundle {i}: VALU={len(valu_ops)}, others={other_engines}")

        print(f"\n{'='*60}")
        print("LAST 10 UNDER-UTILIZED BUNDLES (VALU < 6)")
        print(f"{'='*60}")
        for i, instr in under_utilized[-10:]:
            valu_ops = instr.get("valu", [])
            other_engines = {k: len(v) for k, v in instr.items() if k != "valu"}
            print(f"Bundle {i}: VALU={len(valu_ops)}, others={other_engines}")

        # Check if there are any in the middle (main loop)
        mid_start = n_bundles // 4
        mid_end = 3 * n_bundles // 4
        mid_under = [(i, instr) for i, instr in under_utilized if mid_start < i < mid_end]
        print(f"\n{len(mid_under)} under-utilized bundles in middle (bundles {mid_start}-{mid_end})")

        # Analyze mid under-utilized bundles
        if mid_under:
            print("\nSample of middle under-utilized bundles:")
            for i, instr in mid_under[:5]:
                print(f"  Bundle {i}: {dict((k, len(v)) for k, v in instr.items())}")

        return stats


# =============================================================================
# KernelBuilder - Builds the IR DAG
# =============================================================================

class KernelBuilder:
    def __init__(self, enable_debug: bool = False):
        self.instrs = []
        self.ops: list[Op] = []
        self.const_cache: dict[int, Op] = {}
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}
        self.enable_debug = enable_debug

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    # =========================================================================
    # IR Building Helpers
    # =========================================================================

    def const(self, val: int, batch_id: Optional[int] = None) -> Op:
        """Create a constant Op."""
        if val in self.const_cache:
            return self.const_cache[val]
        op = Op("const", (), (val,), dtype_count=1, batch_id=batch_id)
        self.ops.append(op)
        self.const_cache[val] = op
        return op

    def load(self, addr: Op, batch_id: Optional[int] = None) -> Op:
        """Create a scalar load Op."""
        op = Op("load", (addr,), (), dtype_count=1, batch_id=batch_id)
        self.ops.append(op)
        return op

    def vload(self, addr: Op, batch_id: Optional[int] = None) -> Op:
        """Create a vector load Op."""
        op = Op("vload", (addr,), (), dtype_count=8, batch_id=batch_id)
        self.ops.append(op)
        return op

    def store(self, addr: Op, val: Op, batch_id: Optional[int] = None) -> Op:
        """Create a scalar store Op."""
        op = Op("store", (addr, val), (), dtype_count=1, batch_id=batch_id)
        self.ops.append(op)
        return op

    def vstore(self, addr: Op, val: Op, batch_id: Optional[int] = None) -> Op:
        """Create a vector store Op."""
        op = Op("vstore", (addr, val), (), dtype_count=8, batch_id=batch_id)
        self.ops.append(op)
        return op

    def vbroadcast(self, scalar: Op, batch_id: Optional[int] = None) -> Op:
        """Create a vector broadcast Op."""
        op = Op("vbroadcast", (scalar,), (), dtype_count=8, batch_id=batch_id)
        self.ops.append(op)
        return op

    def binop(self, op_type: str, a: Op, b: Op, batch_id: Optional[int] = None) -> Op:
        """Create a binary operation Op."""
        dtype_count = max(a.dtype_count, b.dtype_count)
        op = Op(op_type, (a, b), (), dtype_count=dtype_count, batch_id=batch_id)
        self.ops.append(op)
        return op

    def add_op(self, a: Op, b: Op, batch_id: Optional[int] = None) -> Op:
        return self.binop("add", a, b, batch_id)

    def sub_op(self, a: Op, b: Op, batch_id: Optional[int] = None) -> Op:
        return self.binop("sub", a, b, batch_id)

    def mul_op(self, a: Op, b: Op, batch_id: Optional[int] = None) -> Op:
        return self.binop("mul", a, b, batch_id)

    def xor_op(self, a: Op, b: Op, batch_id: Optional[int] = None) -> Op:
        return self.binop("xor", a, b, batch_id)

    def and_op(self, a: Op, b: Op, batch_id: Optional[int] = None) -> Op:
        return self.binop("and", a, b, batch_id)

    def or_op(self, a: Op, b: Op, batch_id: Optional[int] = None) -> Op:
        return self.binop("or", a, b, batch_id)

    def shl_op(self, a: Op, b: Op, batch_id: Optional[int] = None) -> Op:
        return self.binop("shl", a, b, batch_id)

    def shr_op(self, a: Op, b: Op, batch_id: Optional[int] = None) -> Op:
        return self.binop("shr", a, b, batch_id)

    def lt_op(self, a: Op, b: Op, batch_id: Optional[int] = None) -> Op:
        return self.binop("lt", a, b, batch_id)

    def multiply_add(self, a: Op, b: Op, c: Op, batch_id: Optional[int] = None) -> Op:
        """Create a multiply-add Op: a * b + c."""
        dtype_count = max(a.dtype_count, b.dtype_count, c.dtype_count)
        op = Op("multiply_add", (a, b, c), (), dtype_count=dtype_count, batch_id=batch_id)
        self.ops.append(op)
        return op

    def vselect(self, cond: Op, a: Op, b: Op, batch_id: Optional[int] = None) -> Op:
        """Create a vector select Op: cond ? a : b."""
        op = Op("vselect", (cond, a, b), (), dtype_count=8, batch_id=batch_id)
        self.ops.append(op)
        return op

    def select_with_where_tree(self, values: list[Op], relative_idx: Op, batch_id: int, is_top: bool = True, vec_one: Op = None) -> Op:
        """Build a balanced binary tree of vselects (recursive, matching tinygrad)."""
        n = len(values)
        if n == 1:
            return values[0]  # Already broadcast, just return it

        mid = n // 2
        left = self.select_with_where_tree(values[:mid], relative_idx, batch_id, False, vec_one)
        right = self.select_with_where_tree(values[mid:], relative_idx, batch_id, False, vec_one)

        # Compute shift: top bit position of [0, n-1]
        shift = n.bit_length() - 2
        # Reuse shared constant vectors
        if not hasattr(self, '_shift_vecs'):
            self._shift_vecs = {}
        if shift not in self._shift_vecs:
            self._shift_vecs[shift] = self.vbroadcast(self.const(shift))
        shift_const = self._shift_vecs[shift]

        if is_top:
            # Top level: just shift
            go_right = self.shr_op(relative_idx, shift_const, batch_id)
        else:
            # Not top: shift and mask to get single bit
            shifted = self.shr_op(relative_idx, shift_const, batch_id)
            go_right = self.and_op(shifted, vec_one, batch_id)

        return self.vselect(go_right, right, left, batch_id)

    def gep(self, vec: Op, offset: int, batch_id: Optional[int] = None) -> Op:
        """Get element pointer - alias into a vector at offset."""
        op = Op("gep", (vec,), (offset,), dtype_count=1, batch_id=batch_id)
        self.ops.append(op)
        return op

    def debug_compare(self, val: Op, key: tuple, batch_id: Optional[int] = None) -> Op:
        """Create a debug compare Op."""
        if not self.enable_debug:
            return None  # Skip debug ops when disabled
        op = Op("debug", (val,), ("compare", key), dtype_count=1, batch_id=batch_id)
        self.ops.append(op)
        return op

    def sink(self, *stores: Op) -> Op:
        """Create a sink Op to terminate the DAG."""
        op = Op("sink", stores, (), dtype_count=1, batch_id=None)
        self.ops.append(op)
        return op

    def pause(self) -> Op:
        """Create a pause Op."""
        op = Op("pause", (), (), dtype_count=1, batch_id=None)
        self.ops.append(op)
        return op

    # =========================================================================
    # Hash function
    # =========================================================================

    def build_hash_ir(self, val: Op, hash_consts: list[tuple[Op, Op]], batch_id: int, round_num: int, batch_offset: int) -> Op:
        """Build the 6-stage hash as IR operations.

        hash_consts: pre-broadcast constant vectors, now includes fused multipliers
        Format: [(const1, const3, fused_mult or None), ...]

        Fusion optimization: For stages where op1="+" and op2="+":
          (val + c1) + (val << shift) = val * (1 + (1<<shift)) + c1
        This reduces 3 ops to 1 multiply_add.
        """
        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            const1, const3, fused_mult = hash_consts[hi]

            # Check for fusion opportunity: op1="+" and op2="+" and op3="<<"
            if op1 == "+" and op2 == "+" and op3 == "<<" and fused_mult is not None:
                # Fused: val * (1 + (1<<shift)) + c1
                val = self.multiply_add(val, fused_mult, const1, batch_id)
            else:
                # Standard 3-op path
                # tmp1 = op1(val, const1)
                if op1 == "+":
                    tmp1 = self.add_op(val, const1, batch_id)
                else:  # "^"
                    tmp1 = self.xor_op(val, const1, batch_id)

                # tmp2 = op3(val, const3)
                if op3 == "<<":
                    tmp2 = self.shl_op(val, const3, batch_id)
                else:  # ">>"
                    tmp2 = self.shr_op(val, const3, batch_id)

                # val = op2(tmp1, tmp2)
                if op2 == "+":
                    val = self.add_op(tmp1, tmp2, batch_id)
                else:  # "^"
                    val = self.xor_op(tmp1, tmp2, batch_id)

            # Debug compare for each element
            if self.enable_debug:
                for vi in range(VLEN):
                    elem = self.gep(val, vi, batch_id)
                    self.debug_compare(elem, (round_num, batch_offset + vi, "hash_stage", hi), batch_id)

        return val

    # =========================================================================
    # Main kernel builder
    # =========================================================================

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """Build the kernel as an IR DAG."""

        # Allocate scratch for header loading (legacy, before IR)
        tmp1 = self.alloc_scratch("tmp1")
        tmp2 = self.alloc_scratch("tmp2")
        tmp3 = self.alloc_scratch("tmp3")

        init_vars = [
            "rounds", "n_nodes", "batch_size", "forest_height",
            "forest_values_p", "inp_indices_p", "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)
        for i, v in enumerate(init_vars):
            self.add("load", ("const", tmp1, i))
            self.add("load", ("load", self.scratch[v], tmp1))

        zero_const = self.scratch_const(0)
        one_const = self.scratch_const(1)
        two_const = self.scratch_const(2)

        self.add("flow", ("pause",))
        self.add("debug", ("comment", "Starting loop"))

        # Now build the IR DAG
        num_groups = batch_size // VLEN

        # Create constant Ops (shared across all batches)
        zero = self.const(0)
        one = self.const(1)
        two = self.const(2)
        n_nodes_const = self.const(n_nodes)

        # Vector constants (broadcast, shared)
        vec_zero = self.vbroadcast(zero)
        vec_one = self.vbroadcast(one)
        vec_two = self.vbroadcast(two)
        vec_n_nodes = self.vbroadcast(n_nodes_const)

        # Load forest values pointer
        forest_ptr_addr = self.const(4)  # mem[4] = forest_values_p
        forest_ptr = self.load(forest_ptr_addr)

        # Load input pointers
        indices_ptr_addr = self.const(5)  # mem[5] = inp_indices_p
        indices_ptr = self.load(indices_ptr_addr)

        values_ptr_addr = self.const(6)  # mem[6] = inp_values_p
        values_ptr = self.load(values_ptr_addr)

        # Pre-broadcast hash constants ONCE (shared across all batches)
        # For stages where op1="+" and op2="+" and op3="<<", we can fuse:
        #   (val + c1) + (val << shift) = val * (1 + (1<<shift)) + c1
        hash_consts: list[tuple[Op, Op, Op]] = []
        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            const1_scalar = self.const(val1)
            const1_vec = self.vbroadcast(const1_scalar)  # batch_id=None (shared)

            # Check if this stage can be fused
            if op1 == "+" and op2 == "+" and op3 == "<<":
                # Fused multiplier: 1 + (1 << shift)
                fused_mult_val = 1 + (1 << val3)
                fused_mult_scalar = self.const(fused_mult_val)
                fused_mult_vec = self.vbroadcast(fused_mult_scalar)
                # No need for const3 in fused case
                hash_consts.append((const1_vec, None, fused_mult_vec))
            else:
                const3_scalar = self.const(val3)
                const3_vec = self.vbroadcast(const3_scalar)  # batch_id=None (shared)
                hash_consts.append((const1_vec, const3_vec, None))

        # Pre-load level values for where-tree
        # Use level 3 threshold only when register pressure allows
        # Estimate based on work factor: rounds * num_groups
        work_factor = rounds * num_groups
        if work_factor <= 512:  # e.g., 16 rounds × 32 groups
            where_tree_threshold = 3
        else:
            where_tree_threshold = 2  # High pressure, skip level 3

        level_vecs: dict[int, list[Op]] = {}
        level_start_vecs: dict[int, Op] = {}

        # Level 0: just the root
        root_val = self.load(forest_ptr)
        vec_root = self.vbroadcast(root_val)  # batch_id=None (shared)
        level_vecs[0] = [vec_root]

        for level in range(1, where_tree_threshold + 1):
            level_start = (1 << level) - 1
            level_size = 1 << level
            level_vecs[level] = []

            # Pre-broadcast level_start (shared)
            level_start_const = self.const(level_start)
            level_start_vecs[level] = self.vbroadcast(level_start_const)

            for li in range(level_size):
                tree_idx = self.const(level_start + li)
                addr = self.add_op(forest_ptr, tree_idx)
                node_val = self.load(addr)
                vec_node = self.vbroadcast(node_val)  # batch_id=None (shared)
                level_vecs[level].append(vec_node)

        # Process groups in phases to manage register pressure
        # Use more phases for high rounds × groups to stay under SCRATCH_SIZE
        work_factor = rounds * num_groups
        if work_factor > 400:  # e.g., 20 rounds × 32 groups = 640
            num_phases = 8
        elif work_factor > 300:
            num_phases = 4
        else:
            num_phases = 2
        groups_per_phase = num_groups // num_phases
        all_stores = []

        for phase in range(num_phases):
            phase_start = phase * groups_per_phase
            phase_end = phase_start + groups_per_phase

            # Load initial values for this phase's groups
            group_values: list[Op] = []
            group_indices: list[Op] = []

            for group in range(phase_start, phase_end):
                batch_id = group
                group_offset = group * VLEN
                offset_const = self.const(group_offset)

                # Load values
                val_addr = self.add_op(values_ptr, offset_const, batch_id)
                vals = self.vload(val_addr, batch_id)
                group_values.append(vals)

                # Load indices
                idx_addr = self.add_op(indices_ptr, offset_const, batch_id)
                idxs = self.vload(idx_addr, batch_id)
                group_indices.append(idxs)

            # Process all rounds for this phase
            for round_num in range(rounds):
                level = round_num % (forest_height + 1)

                for local_group, group in enumerate(range(phase_start, phase_end)):
                    batch_id = group
                    group_offset = group * VLEN

                    vals = group_values[local_group]
                    idxs = group_indices[local_group]

                    # Debug checks
                    if self.enable_debug:
                        for vi in range(VLEN):
                            idx_elem = self.gep(idxs, vi, batch_id)
                            val_elem = self.gep(vals, vi, batch_id)
                            self.debug_compare(idx_elem, (round_num, group_offset + vi, "idx"), batch_id)
                            self.debug_compare(val_elem, (round_num, group_offset + vi, "val"), batch_id)

                    if level == 0:
                        # At root: broadcast root value, reset indices to 0
                        node_vals = level_vecs[0][0]
                        idxs = vec_zero

                    elif level <= where_tree_threshold:
                        # Use manual where-tree
                        vec_level_start = level_start_vecs[level]
                        relative_idx = self.sub_op(idxs, vec_level_start, batch_id)

                        if level == 1:
                            node_vals = self.vselect(relative_idx, level_vecs[1][1], level_vecs[1][0], batch_id)
                        elif level == 2:
                            bit0 = self.and_op(relative_idx, vec_one, batch_id)
                            left = self.vselect(bit0, level_vecs[2][1], level_vecs[2][0], batch_id)
                            right = self.vselect(bit0, level_vecs[2][3], level_vecs[2][2], batch_id)
                            bit1 = self.shr_op(relative_idx, vec_one, batch_id)
                            node_vals = self.vselect(bit1, right, left, batch_id)
                        elif level == 3 and 3 in level_vecs:
                            # 8 values: 7 selects (binary tree)
                            v = level_vecs[3]
                            bit0 = self.and_op(relative_idx, vec_one, batch_id)
                            bit1 = self.shr_op(relative_idx, vec_one, batch_id)
                            bit1 = self.and_op(bit1, vec_one, batch_id)
                            bit2 = self.shr_op(relative_idx, vec_two, batch_id)
                            sel_01 = self.vselect(bit0, v[1], v[0], batch_id)
                            sel_23 = self.vselect(bit0, v[3], v[2], batch_id)
                            sel_45 = self.vselect(bit0, v[5], v[4], batch_id)
                            sel_67 = self.vselect(bit0, v[7], v[6], batch_id)
                            sel_0123 = self.vselect(bit1, sel_23, sel_01, batch_id)
                            sel_4567 = self.vselect(bit1, sel_67, sel_45, batch_id)
                            node_vals = self.vselect(bit2, sel_4567, sel_0123, batch_id)

                    else:
                        # Large level: scattered loads
                        loaded_elems = []
                        for vi in range(VLEN):
                            idx_elem = self.gep(idxs, vi, batch_id)
                            addr = self.add_op(forest_ptr, idx_elem, batch_id)
                            node_val = self.load(addr, batch_id)
                            loaded_elems.append(node_val)

                        node_vals = Op("vectorize", tuple(loaded_elems), (), dtype_count=8, batch_id=batch_id)
                        self.ops.append(node_vals)

                    # Debug check for node_val
                    if self.enable_debug:
                        for vi in range(VLEN):
                            elem = self.gep(node_vals, vi, batch_id)
                            self.debug_compare(elem, (round_num, group_offset + vi, "node_val"), batch_id)

                    # XOR values with node values
                    vals = self.xor_op(vals, node_vals, batch_id)

                    # Hash
                    vals = self.build_hash_ir(vals, hash_consts, batch_id, round_num, group_offset)

                    # Debug check after hashing
                    if self.enable_debug:
                        for vi in range(VLEN):
                            elem = self.gep(vals, vi, batch_id)
                            self.debug_compare(elem, (round_num, group_offset + vi, "hashed_val"), batch_id)

                    # Tree navigation: idx = 2 * idx + (1 if even else 2)
                    is_odd = self.and_op(vals, vec_one, batch_id)
                    offset = self.add_op(vec_one, is_odd, batch_id)
                    idxs = self.multiply_add(idxs, vec_two, offset, batch_id)

                    # Debug check after navigation
                    if self.enable_debug:
                        for vi in range(VLEN):
                            elem = self.gep(idxs, vi, batch_id)
                            self.debug_compare(elem, (round_num, group_offset + vi, "next_idx"), batch_id)

                    # Wrap check at level == forest_height
                    if level == forest_height:
                        in_bounds = self.lt_op(idxs, vec_n_nodes, batch_id)
                        idxs = self.mul_op(idxs, in_bounds, batch_id)

                    # Debug check after wrapping
                    if self.enable_debug:
                        for vi in range(VLEN):
                            elem = self.gep(idxs, vi, batch_id)
                            self.debug_compare(elem, (round_num, group_offset + vi, "wrapped_idx"), batch_id)

                    group_values[local_group] = vals
                    group_indices[local_group] = idxs

            # Store results for this phase
            for local_group, group in enumerate(range(phase_start, phase_end)):
                batch_id = group
                group_offset = group * VLEN
                offset_const = self.const(group_offset)

                val_addr = self.add_op(values_ptr, offset_const, batch_id)
                store_val = self.vstore(val_addr, group_values[local_group], batch_id)
                all_stores.append(store_val)

                idx_addr = self.add_op(indices_ptr, offset_const, batch_id)
                store_idx = self.vstore(idx_addr, group_indices[local_group], batch_id)
                all_stores.append(store_idx)

        # Create sink
        self.sink(*all_stores)

        # Schedule, allocate registers, render
        import time
        t0 = time.time()
        print(f"Generated {len(self.ops)} ops")

        t1 = time.time()
        packer = VLIWPacker(self.ops)
        t2 = time.time()
        bundles = packer.pack()
        t3 = time.time()

        alloc = RegisterAllocator(bundles)
        t4 = time.time()

        print(f"Timing: VLIWPacker init={t2-t1:.2f}s, pack={t3-t2:.2f}s, RegisterAllocator={t4-t3:.2f}s")
        print(f"Registers used: {alloc.total}, Bundles: {len(bundles)}")
        assert alloc.total <= SCRATCH_SIZE, f"Register allocation exceeded scratch size: {alloc.total} > {SCRATCH_SIZE}"

        renderer = Renderer(bundles, alloc)
        # renderer.analyze_utilization()  # Uncomment for profiling
        scheduled_instrs = renderer.render()

        self.instrs.extend(scheduled_instrs)
        self.instrs.append({"flow": [("pause",)]})


BASELINE = 147734


def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


if __name__ == "__main__":
    unittest.main()
