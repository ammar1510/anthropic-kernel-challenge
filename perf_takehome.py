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

from collections import defaultdict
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


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        # Simple slot packing that just uses one slot per instruction bundle
        instrs = []
        for engine, slot in slots:
            instrs.append({engine: [slot]})
        return instrs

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

    def build_hash(self, val_hash_addr, tmp1, tmp2, round, i):
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            slots.append(("alu", (op1, tmp1, val_hash_addr, self.scratch_const(val1))))
            slots.append(("alu", (op3, tmp2, val_hash_addr, self.scratch_const(val3))))
            slots.append(("alu", (op2, val_hash_addr, tmp1, tmp2)))
            slots.append(("debug", ("compare", val_hash_addr, (round, i, "hash_stage", hi))))

        return slots

    def build_hash_vector(self, vec_base_addr, vtmp1, vtmp2, round, group_offset):
        """Vectorized hash for VLEN values starting at vec_base_addr"""
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            # Broadcast constant val1 to vtmp1
            val1_const = self.scratch_const(val1)
            slots.append(("valu", ("vbroadcast", vtmp1, val1_const)))
            slots.append(("valu", (op1, vtmp1, vec_base_addr, vtmp1)))

            # Broadcast constant val3 to vtmp2
            val3_const = self.scratch_const(val3)
            slots.append(("valu", ("vbroadcast", vtmp2, val3_const)))
            slots.append(("valu", (op3, vtmp2, vec_base_addr, vtmp2)))

            # Combine results
            slots.append(("valu", (op2, vec_base_addr, vtmp1, vtmp2)))

            # Debug compare for each element in the vector
            for vi in range(VLEN):
                i = group_offset + vi
                slots.append(("debug", ("compare", vec_base_addr + vi, (round, i, "hash_stage", hi))))

        return slots

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Like reference_kernel2 but building actual instructions.
        Scalar implementation using only scalar ALU and load/store.
        """
        tmp1 = self.alloc_scratch("tmp1")
        tmp2 = self.alloc_scratch("tmp2")
        tmp3 = self.alloc_scratch("tmp3")
        # Scratch space addresses
        init_vars = [
            "rounds",
            "n_nodes",
            "batch_size",
            "forest_height",
            "forest_values_p",
            "inp_indices_p",
            "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)
        for i, v in enumerate(init_vars):
            self.add("load", ("const", tmp1, i))
            self.add("load", ("load", self.scratch[v], tmp1))

        zero_const = self.scratch_const(0)
        one_const = self.scratch_const(1)
        two_const = self.scratch_const(2)

        # Pause instructions are matched up with yield statements in the reference
        # kernel to let you debug at intermediate steps. The testing harness in this
        # file requires these match up to the reference kernel's yields, but the
        # submission harness ignores them.
        self.add("flow", ("pause",))
        # Any debug engine instruction is ignored by the submission simulator
        self.add("debug", ("comment", "Starting loop"))

        body = []  # array of slots

        # Keep ALL walkers in scratch space for the entire computation
        # batch_size = 256, so we allocate 256 slots for indices and 256 for values
        scratch_indices = self.alloc_scratch("scratch_indices", batch_size)
        scratch_values = self.alloc_scratch("scratch_values", batch_size)

        # Vector temporaries for vectorized operations
        vtmp1 = self.alloc_scratch("vtmp1", VLEN)
        vtmp2 = self.alloc_scratch("vtmp2", VLEN)
        vtmp_nodes = self.alloc_scratch("vtmp_nodes", VLEN)  # For storing node values

        # Pre-broadcast constant vectors (reused throughout)
        vec_zero = self.alloc_scratch("vec_zero", VLEN)
        vec_one = self.alloc_scratch("vec_one", VLEN)
        vec_two = self.alloc_scratch("vec_two", VLEN)
        vec_n_nodes = self.alloc_scratch("vec_n_nodes", VLEN)

        # Scalar scratch registers
        tmp_addr = self.alloc_scratch("tmp_addr")

        num_groups = batch_size // VLEN

        # Broadcast constants to vectors once (before main loop)
        body.append(("valu", ("vbroadcast", vec_zero, zero_const)))
        body.append(("valu", ("vbroadcast", vec_one, one_const)))
        body.append(("valu", ("vbroadcast", vec_two, two_const)))
        body.append(("valu", ("vbroadcast", vec_n_nodes, self.scratch["n_nodes"])))

        # Load ALL indices and values from memory into scratch at the beginning
        for group in range(num_groups):
            group_offset = group * VLEN
            group_offset_const = self.scratch_const(group_offset)

            # Load vector of indices
            body.append(("alu", ("+", tmp_addr, self.scratch["inp_indices_p"], group_offset_const)))
            body.append(("load", ("vload", scratch_indices + group_offset, tmp_addr)))

            # Load vector of values
            body.append(("alu", ("+", tmp_addr, self.scratch["inp_values_p"], group_offset_const)))
            body.append(("load", ("vload", scratch_values + group_offset, tmp_addr)))

        # Process all rounds entirely in scratch space
        for round in range(rounds):
            for group in range(num_groups):
                group_offset = group * VLEN
                vec_indices = scratch_indices + group_offset
                vec_values = scratch_values + group_offset

                # Load node values for all VLEN walkers (scalar loads since different addresses)
                for vi in range(VLEN):
                    i = group_offset + vi
                    idx_addr = vec_indices + vi
                    val_addr = vec_values + vi

                    body.append(("debug", ("compare", idx_addr, (round, i, "idx"))))
                    body.append(("debug", ("compare", val_addr, (round, i, "val"))))

                    # node_val = mem[forest_values_p + idx], store into vtmp_nodes[vi]
                    body.append(("alu", ("+", tmp_addr, self.scratch["forest_values_p"], idx_addr)))
                    body.append(("load", ("load", vtmp_nodes + vi, tmp_addr)))
                    body.append(("debug", ("compare", vtmp_nodes + vi, (round, i, "node_val"))))

                # Vectorized XOR: vec_values = vec_values ^ vtmp_nodes
                body.append(("valu", ("^", vec_values, vec_values, vtmp_nodes)))

                # Hash all VLEN values in parallel using vectorized operations
                body.extend(self.build_hash_vector(vec_values, vtmp1, vtmp2, round, group_offset))

                # Debug check after hashing
                for vi in range(VLEN):
                    i = group_offset + vi
                    body.append(("debug", ("compare", vec_values + vi, (round, i, "hashed_val"))))

                # Vectorized tree navigation using vselect
                # Check if value is even: vtmp1 = (vec_values % 2)
                body.append(("valu", ("%", vtmp1, vec_values, vec_two)))

                # vtmp1 = (vtmp1 == 0) - true if even
                body.append(("valu", ("==", vtmp1, vtmp1, vec_zero)))

                # vtmp_nodes = select(vtmp1, 1, 2) - choose 1 if even, 2 if odd
                body.append(("flow", ("vselect", vtmp_nodes, vtmp1, vec_one, vec_two)))

                # vec_indices = 2 * vec_indices + offset
                body.append(("valu", ("*", vec_indices, vec_indices, vec_two)))
                body.append(("valu", ("+", vec_indices, vec_indices, vtmp_nodes)))

                # Debug check after multiplication and addition
                for vi in range(VLEN):
                    i = group_offset + vi
                    body.append(("debug", ("compare", vec_indices + vi, (round, i, "next_idx"))))

                # Wrap indices: vec_indices = (vec_indices < n_nodes) ? vec_indices : 0
                body.append(("valu", ("<", vtmp1, vec_indices, vec_n_nodes)))
                body.append(("flow", ("vselect", vec_indices, vtmp1, vec_indices, vec_zero)))

                # Debug check after wrapping
                for vi in range(VLEN):
                    i = group_offset + vi
                    body.append(("debug", ("compare", vec_indices + vi, (round, i, "wrapped_idx"))))

        # Store only values back to memory at the end (test doesn't check indices)
        for group in range(num_groups):
            group_offset = group * VLEN
            group_offset_const = self.scratch_const(group_offset)

            # Store vector of values
            body.append(("alu", ("+", tmp_addr, self.scratch["inp_values_p"], group_offset_const)))
            body.append(("store", ("vstore", tmp_addr, scratch_values + group_offset)))

        body_instrs = self.build(body)
        self.instrs.extend(body_instrs)
        # Required to match with the yield in reference_kernel2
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
    # print(kb.instrs)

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
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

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

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
