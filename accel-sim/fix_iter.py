#!/usr/bin/env python3
"""Fix badapt: use .begin() not .end() for m_last_supervised_issued, and
restore the real policy body (the stub was only an isolation test).

lrr_scheduler uses .end() because its ordering never dereferences the
iterator. Any greedy ordering (ORDERING_GREEDY_THEN_PRIORITY_FUNC) DOES
dereference it, so .end() is an immediate segfault. gto_scheduler uses
.begin() for exactly this reason.
"""
from pathlib import Path

SRC = Path.home() / "accel-sim-framework/gpu-simulator/gpgpu-sim/src/gpgpu-sim"

# --- 1. the iterator fix, inside badapt's class declaration only ---
h = SRC / "shader.h"
t = h.read_text()
s = t.index("class badapt_scheduler : public scheduler_unit {")
e = t.index("class rrr_scheduler : public scheduler_unit {")
block = t[s:e]
assert "m_supervised_warps.end();" in block, "anchor missing"
block = block.replace("m_supervised_warps.end();", "m_supervised_warps.begin();")
h.write_text(t[:s] + block + t[e:])
print("shader.h: .end() -> .begin()")

# --- 2. restore the real policy ---
cc = SRC / "shader.cc"
t = cc.read_text()
s = t.index("void badapt_scheduler::order_warps() {")
e = t.index("void gto_scheduler::order_warps() {")
REAL = '''void badapt_scheduler::order_warps() {
  m_next_cycle_prioritized_warps.clear();

  // Baseline: produce exactly the GTO order. Everything below only reorders
  // this, so in the uninteresting case badapt IS gto -- which keeps the
  // comparison honest.
  order_by_priority(m_next_cycle_prioritized_warps, m_supervised_warps,
                    m_last_supervised_issued, m_supervised_warps.size(),
                    ORDERING_GREEDY_THEN_PRIORITY_FUNC,
                    scheduler_unit::sort_warps_by_oldest_dynamic_id);

  // SIGNAL 1 -- memory pipeline back-pressure. m_mem_out is the output port
  // into the memory pipeline; no free slot means memory instructions cannot
  // issue. That is precisely what the profiler reports as LG Throttle.
  if (m_mem_out == NULL) return;
  if (m_mem_out->has_free()) return;   // not congested: nothing to steer

  // SIGNAL 2 -- scheduling freedom. Only warps with a decoded instruction
  // waiting can actually issue.
  unsigned eligible = 0;
  for (unsigned i = 0; i < m_next_cycle_prioritized_warps.size(); i++) {
    shd_warp_t *w = m_next_cycle_prioritized_warps[i];
    if (w != NULL && !w->done_exit() && !w->ibuffer_empty()) eligible++;
  }
  // Too few choices: steering risks starving the one warp that could run.
  if (eligible <= m_low_eligible_threshold) return;

  // ADAPTIVE PATH -- stable partition of the GTO order. Warps whose next
  // instruction is not a memory op go ahead of those that would pile onto the
  // blocked pipe. Partitioning the GTO order preserves GTO priority within
  // each group, so the memory/non-memory split is the only new variable.
  std::vector<shd_warp_t *> keep, deferred;
  keep.reserve(m_next_cycle_prioritized_warps.size());
  for (unsigned i = 0; i < m_next_cycle_prioritized_warps.size(); i++) {
    shd_warp_t *w = m_next_cycle_prioritized_warps[i];
    bool is_mem = false;
    if (w != NULL && !w->done_exit() && !w->ibuffer_empty()) {
      const warp_inst_t *inst = w->ibuffer_next_inst();
      if (inst != NULL && (inst->op == LOAD_OP || inst->op == STORE_OP))
        is_mem = true;
    }
    if (is_mem) deferred.push_back(w);
    else        keep.push_back(w);
  }
  // Deferred, never dropped: if no compute warp can issue, memory warps still
  // get their turn. Dropping them would deadlock a memory-bound kernel.
  keep.insert(keep.end(), deferred.begin(), deferred.end());
  m_next_cycle_prioritized_warps.swap(keep);
}

'''
cc.write_text(t[:s] + REAL + t[e:])
print("shader.cc: restored real policy")
