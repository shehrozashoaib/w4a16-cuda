#!/usr/bin/env python3
"""ISOLATION TEST: make badapt's body byte-identical to gto.

If it still segfaults, the fault is in class registration/construction.
If it runs, the fault is in the policy logic.
"""
from pathlib import Path

p = Path.home() / "accel-sim-framework/gpu-simulator/gpgpu-sim/src/gpgpu-sim/shader.cc"
t = p.read_text()
s = t.index("void badapt_scheduler::order_warps() {")
e = t.index("void gto_scheduler::order_warps() {")
stub = """void badapt_scheduler::order_warps() {
  order_by_priority(m_next_cycle_prioritized_warps, m_supervised_warps,
                    m_last_supervised_issued, m_supervised_warps.size(),
                    ORDERING_GREEDY_THEN_PRIORITY_FUNC,
                    scheduler_unit::sort_warps_by_oldest_dynamic_id);
}

"""
p.write_text(t[:s] + stub + t[e:])
print("stubbed badapt to be identical to gto")
