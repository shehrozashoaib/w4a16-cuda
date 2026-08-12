#!/usr/bin/env python3
"""
Add a `badapt` (bottleneck-adaptive) warp scheduler to GPGPU-Sim.

Four edits, exactly as described:
  1. shader.h  -- enum value
  2. shader.h  -- class declaration
  3. shader.cc -- config-string dispatch
  4. shader.cc -- switch case + order_warps() implementation

Idempotent: re-running is a no-op. Keeps .orig backups on first run.
"""
import shutil
import sys
from pathlib import Path

SRC = Path.home() / "accel-sim-framework/gpu-simulator/gpgpu-sim/src/gpgpu-sim"
H, CC = SRC / "shader.h", SRC / "shader.cc"

# ---------------------------------------------------------------- 1. enum
ENUM_OLD = """  CONCRETE_SCHEDULER_OLDEST_FIRST,
  NUM_CONCRETE_SCHEDULERS"""
ENUM_NEW = """  CONCRETE_SCHEDULER_OLDEST_FIRST,
  CONCRETE_SCHEDULER_BADAPT,
  NUM_CONCRETE_SCHEDULERS"""

# ------------------------------------------------------- 2. class declaration
CLASS_ANCHOR = "class rrr_scheduler : public scheduler_unit {"
CLASS_NEW = '''// Bottleneck-adaptive scheduler.
//
// Ported from the mechanistic model in this project. The idea: when the memory
// pipeline is congested AND there is enough scheduling freedom to matter,
// deprioritise warps whose next instruction would feed the congested pipe.
// Otherwise fall through to plain GTO.
//
// Prediction on record before running it: this should show no improvement on
// W4A16 decode, because a throughput resource is saturated and warp SELECTION
// cannot change the rate of a full pipe.
class badapt_scheduler : public scheduler_unit {
 public:
  badapt_scheduler(shader_core_stats *stats, shader_core_ctx *shader,
                   Scoreboard *scoreboard, simt_stack **simt,
                   std::vector<shd_warp_t *> *warp, register_set *sp_out,
                   register_set *dp_out, register_set *sfu_out,
                   register_set *int_out, register_set *tensor_core_out,
                   std::vector<register_set *> &spec_cores_out,
                   register_set *mem_out, int id)
      : scheduler_unit(stats, shader, scoreboard, simt, warp, sp_out, dp_out,
                       sfu_out, int_out, tensor_core_out, spec_cores_out,
                       mem_out, id),
        m_low_eligible_threshold(4) {}
  virtual ~badapt_scheduler() {}
  virtual void order_warps();
  virtual void done_adding_supervised_warps() {
    m_last_supervised_issued = m_supervised_warps.end();
  }

 private:
  unsigned m_low_eligible_threshold;
};

'''

# ------------------------------------------------------------- 3. dispatch
DISP_OLD = 'sched_config.find("lrr") != std::string::npos ? CONCRETE_SCHEDULER_LRR'
DISP_NEW = ('sched_config.find("badapt") != std::string::npos\n'
            '          ? CONCRETE_SCHEDULER_BADAPT\n'
            '      : sched_config.find("lrr") != std::string::npos '
            '? CONCRETE_SCHEDULER_LRR')

# ----------------------------------------------------------- 4a. switch case
CASE_ANCHOR = "      case CONCRETE_SCHEDULER_LRR:"
CASE_NEW = """      case CONCRETE_SCHEDULER_BADAPT:
        schedulers.push_back(new badapt_scheduler(
            m_stats, this, m_scoreboard, m_simt_stack, &m_warp,
            &m_pipeline_reg[ID_OC_SP], &m_pipeline_reg[ID_OC_DP],
            &m_pipeline_reg[ID_OC_SFU], &m_pipeline_reg[ID_OC_INT],
            &m_pipeline_reg[ID_OC_TENSOR_CORE], m_specilized_dispatch_reg,
            &m_pipeline_reg[ID_OC_MEM], i));
        break;
"""

# ------------------------------------------------------ 4b. the policy itself
IMPL_ANCHOR = "void gto_scheduler::order_warps() {"
IMPL_NEW = '''void badapt_scheduler::order_warps() {
  // The output list must be rebuilt from scratch every cycle.
  m_next_cycle_prioritized_warps.clear();

  // SIGNAL 1 -- is the memory pipeline back-pressured right now?
  // m_mem_out is the output port into the memory pipeline. When it has no free
  // slot, memory instructions cannot issue. That is exactly the condition the
  // profiler reports as LG Throttle.
  const bool mem_congested = (m_mem_out->has_free() == false);

  // SIGNAL 2 -- how much scheduling freedom is there? A warp only counts if it
  // has not exited, is not stalled on a dependency, and actually has a decoded
  // instruction waiting.
  unsigned eligible = 0;
  for (std::vector<shd_warp_t *>::const_iterator it = m_supervised_warps.begin();
       it != m_supervised_warps.end(); ++it) {
    shd_warp_t *w = *it;
    if (w != NULL && !w->done_exit() && !w->waiting() && !w->ibuffer_empty())
      eligible++;
  }

  // FALLBACK -- with little freedom, or no congestion, there is nothing useful
  // to steer, so behave exactly like GTO. Being identical to the baseline in
  // the uninteresting case keeps the comparison honest: any measured
  // difference must come from the congested path below.
  if (eligible <= m_low_eligible_threshold || !mem_congested) {
    order_by_priority(m_next_cycle_prioritized_warps, m_supervised_warps,
                      m_last_supervised_issued, m_supervised_warps.size(),
                      ORDERING_GREEDY_THEN_PRIORITY_FUNC,
                      scheduler_unit::sort_warps_by_oldest_dynamic_id);
    return;
  }

  // ADAPTIVE PATH -- congested and we have choices. Build the GTO order first,
  // then stably split it: warps whose next instruction is NOT a memory op go
  // ahead of those that would pile onto the blocked pipe. Splitting a GTO-
  // ordered list rather than the raw list preserves GTO's relative priority
  // inside each group, so the only variable is the memory/non-memory split.
  std::vector<shd_warp_t *> gto_order;
  order_by_priority(gto_order, m_supervised_warps, m_last_supervised_issued,
                    m_supervised_warps.size(),
                    ORDERING_GREEDY_THEN_PRIORITY_FUNC,
                    scheduler_unit::sort_warps_by_oldest_dynamic_id);

  std::vector<shd_warp_t *> deferred;
  for (std::vector<shd_warp_t *>::iterator it = gto_order.begin();
       it != gto_order.end(); ++it) {
    shd_warp_t *w = *it;
    bool is_mem = false;
    if (w != NULL && !w->done_exit() && !w->ibuffer_empty()) {
      const warp_inst_t *inst = w->ibuffer_next_inst();
      if (inst != NULL && (inst->op == LOAD_OP || inst->op == STORE_OP))
        is_mem = true;
    }
    if (is_mem)
      deferred.push_back(w);          // would feed the congested pipe
    else
      m_next_cycle_prioritized_warps.push_back(w);
  }
  // Deferred, not dropped: if nothing else can issue, these still get a turn.
  m_next_cycle_prioritized_warps.insert(m_next_cycle_prioritized_warps.end(),
                                        deferred.begin(), deferred.end());
}

'''


def patch(path, edits):
    text = path.read_text()
    orig = text
    backup = path.with_suffix(path.suffix + ".orig")
    if not backup.exists():
        shutil.copy2(path, backup)
    for label, old, new, mode in edits:
        if new.strip().split("\n")[0] in text and mode == "insert_before" \
                and "badapt" in text:
            print(f"  [skip] {label} (already applied)")
            continue
        if old not in text:
            print(f"  [FAIL] {label}: anchor not found")
            return False
        if mode == "replace":
            if new in text:
                print(f"  [skip] {label} (already applied)")
                continue
            text = text.replace(old, new, 1)
        else:  # insert_before
            text = text.replace(old, new + old, 1)
        print(f"  [ok]   {label}")
    if text != orig:
        path.write_text(text)
    return True


print(f"patching {H}")
ok = patch(H, [
    ("1. enum value", ENUM_OLD, ENUM_NEW, "replace"),
    ("2. class declaration", CLASS_ANCHOR, CLASS_NEW, "insert_before"),
])
print(f"patching {CC}")
ok &= patch(CC, [
    ("3. config dispatch", DISP_OLD, DISP_NEW, "replace"),
    ("4a. switch case", CASE_ANCHOR, CASE_NEW, "insert_before"),
    ("4b. order_warps impl", IMPL_ANCHOR, IMPL_NEW, "insert_before"),
])
sys.exit(0 if ok else 1)
