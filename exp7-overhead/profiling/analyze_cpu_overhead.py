"""
CPU Non-Overlap Analysis: Quantify exposed (non-overlapped) CPU overhead
=======================================================================

This script identifies CPU time that is NOT hidden behind GPU execution —
i.e. CPU work that directly adds to wall-clock time and represents
a real optimization target.

Method:
  1. For each step (bounded by NVTX step_X markers):
     - Merge all GPU kernel intervals → GPU busy timeline
     - Check each CPU runtime API interval against the GPU busy timeline
     - Non-overlapped CPU time = CPU intervals falling in GPU idle gaps
  2. Same breakdown per training phase (forward_and_loss, backward, optimizer)
  3. Report:
     - Exposed CPU ratio = non-overlap CPU / wall time (lower is better)
     - Per-phase exposed CPU breakdown
     - Top CPU APIs causing exposure (bottleneck candidates)
     - CPU thread scheduling stalls (if cpuctxsw was collected)

Usage:
  python analyze_cpu_overhead.py <sqlite_db_path>

Requires:
  nsys export -t sqlite -o <output>.sqlite <input>.nsys-rep
"""

import sqlite3
import bisect
import sys


def merge_intervals(intervals):
    """Merge overlapping (start, end) intervals, return total merged duration and list."""
    if not intervals:
        return 0, []
    sorted_iv = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_iv[0]]
    for s, e in sorted_iv[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    total_ns = sum(e - s for s, e in merged)
    return total_ns, merged


def check_overlap(cpu_start, cpu_end, merged_gpu):
    """Check if CPU interval [cpu_start, cpu_end) overlaps with any merged GPU interval.

    Using binary search on GPU end times for efficiency.
    Returns True if any overlap exists.
    """
    if not merged_gpu:
        return False
    gpu_ends = [iv[1] for iv in merged_gpu]
    idx = bisect.bisect_right(gpu_ends, cpu_start)
    for check_idx in (idx - 1, idx):
        if 0 <= check_idx < len(merged_gpu):
            gs, ge = merged_gpu[check_idx]
            if cpu_start < ge and cpu_end > gs:
                return True
    return False


def analyze_range(cur, range_start, range_end, label="", top_n=10):
    """Analyze CPU-GPU overlap for a specific time range.

    Returns a dict with all metrics.
    """
    result = {
        "label": label,
        "wall_ns": range_end - range_start,
        "cpu_total_ns": 0,
        "cpu_overlap_ns": 0,
        "cpu_non_overlap_ns": 0,
        "gpu_busy_ns": 0,
        "top_non_overlap_apis": [],
        "cpu_api_count": 0,
    }

    # Get merged GPU intervals for this range
    cur.execute(
        "SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL "
        "WHERE start >= ? AND end <= ? ORDER BY start",
        (range_start, range_end),
    )
    gpu_intervals = [(r[0], r[1]) for r in cur.fetchall()]
    gpu_busy_ns, merged_gpu = merge_intervals(gpu_intervals)
    result["gpu_busy_ns"] = gpu_busy_ns

    # Get all CPU runtime API calls in this range
    cur.execute(
        "SELECT r.start, r.end, s.value "
        "FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
        "JOIN StringIds s ON r.nameId = s.id "
        "WHERE r.start >= ? AND r.end <= ?",
        (range_start, range_end),
    )
    cpu_calls = cur.fetchall()
    result["cpu_api_count"] = len(cpu_calls)

    # Per-API overlap tracking
    api_stats = {}  # api_name -> {overlap_ns, non_overlap_ns, count}

    for cpu_start, cpu_end, api_name in cpu_calls:
        duration = cpu_end - cpu_start
        result["cpu_total_ns"] += duration

        overlaps = check_overlap(cpu_start, cpu_end, merged_gpu)

        # Strip version suffix for grouping
        short_name = api_name.split("_v")[0]

        if short_name not in api_stats:
            api_stats[short_name] = {"overlap_ns": 0, "non_overlap_ns": 0, "count": 0}

        if overlaps:
            result["cpu_overlap_ns"] += duration
            api_stats[short_name]["overlap_ns"] += duration
        else:
            result["cpu_non_overlap_ns"] += duration
            api_stats[short_name]["non_overlap_ns"] += duration
        api_stats[short_name]["count"] += 1

    # Rank APIs by non-overlap time
    ranked = sorted(api_stats.items(),
                    key=lambda x: x[1]["non_overlap_ns"], reverse=True)
    result["top_non_overlap_apis"] = ranked[:top_n]

    return result


def analyze_context_switches(cur, range_start, range_end):
    """Analyze CPU context switch events if cpuctxsw was collected.

    Returns None if the table doesn't exist.
    """
    try:
        cur.execute(
            "SELECT COUNT(*) FROM sqlite_master "
            "WHERE type='table' AND name LIKE '%context%'"
        )
        if not cur.fetchone()[0]:
            return None

        cur.execute(
            "SELECT COUNT(*), SUM(end-start) FROM NVTX_EVENTS_OSRT "
            "WHERE text LIKE '%sched_switch%' "
            "AND start >= ? AND end <= ?",
            (range_start, range_end),
        )
        row = cur.fetchone()
        if row and row[0]:
            return {"switch_count": row[0], "total_ns": row[1] or 0}
    except Exception:
        pass
    return None


def analyze_cpu_sampling(cur, range_start, range_end):
    """Analyze CPU IP samples if --sample=cpu was used.

    Returns top sampled function names.
    """
    try:
        cur.execute(
            "SELECT COUNT(*) FROM sqlite_master "
            "WHERE type='table' AND name LIKE '%IP%'"
        )
        if not cur.fetchone()[0]:
            return None

        cur.execute(
            "SELECT text, COUNT(*) as cnt "
            "FROM IP_EVENTS "
            "WHERE start >= ? AND end <= ? "
            "GROUP BY text ORDER BY cnt DESC LIMIT 10",
            (range_start, range_end),
        )
        return cur.fetchall()
    except Exception:
        pass
    return None


def main():
    db_path = sys.argv[1] if len(sys.argv) > 1 else "deepseek_moe_ga_exp7.sqlite"
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # ── 1. Locate step boundaries ──────────────────────────────────
    cur.execute(
        "SELECT text, start, end FROM NVTX_EVENTS "
        "WHERE text LIKE 'step_%' ORDER BY start"
    )
    all_steps = cur.fetchall()
    print(f"Found {len(all_steps)} step NVTX markers")

    stable_steps = [(t, s, e) for t, s, e in all_steps
                    if t in [f"step_{i}" for i in range(1, 11)]]
    n = len(stable_steps)
    print(f"Analyzing {n} stable steps\n")

    # ── 2. Per-step analysis ───────────────────────────────────────
    print(f"{'='*70}")
    print(f"PER-STEP EXPOSED CPU BREAKDOWN")
    print(f"{'='*70}")

    step_results = []
    for step_text, step_start, step_end in stable_steps:
        r = analyze_range(cur, step_start, step_end, label=step_text)
        step_results.append(r)

        wall_s = r["wall_ns"] / 1e9
        gpu_busy_s = r["gpu_busy_ns"] / 1e9
        cpu_non_s = r["cpu_non_overlap_ns"] / 1e9
        cpu_total_s = r["cpu_total_ns"] / 1e9
        gpu_idle_s = wall_s - gpu_busy_s
        exposed_pct = (cpu_non_s / wall_s * 100) if wall_s > 0 else 0
        gpu_util = (gpu_busy_s / wall_s * 100) if wall_s > 0 else 0

        print(f"\n  {r['label']}: wall={wall_s:.3f}s  "
              f"GPU util={gpu_util:.1f}%  "
              f"exposed CPU={cpu_non_s:.4f}s ({exposed_pct:.2f}%)")
        print(f"    GPU busy: {gpu_busy_s:.4f}s  "
              f"GPU idle: {gpu_idle_s:.4f}s")
        print(f"    CPU total: {cpu_total_s:.4f}s  "
              f"CPU overlapped: {r['cpu_overlap_ns']/1e9:.4f}s  "
              f"CPU exposed: {cpu_non_s:.4f}s")
        if r["top_non_overlap_apis"]:
            print(f"    Top exposed CPU APIs:")
            for api, stats in r["top_non_overlap_apis"][:5]:
                if stats["non_overlap_ns"] > 0:
                    print(f"      {api:45s}: {stats['non_overlap_ns']/1e9:.4f}s "
                          f"(of {stats['overlap_ns']/1e9+stats['non_overlap_ns']/1e9:.4f}s total)")

    # ── 3. Aggregate average ───────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"AGGREGATE AVERAGE (Steps 1-{n})")
    print(f"{'='*70}")

    avg_wall = sum(r["wall_ns"] for r in step_results) / n
    avg_gpu_busy = sum(r["gpu_busy_ns"] for r in step_results) / n
    avg_cpu_total = sum(r["cpu_total_ns"] for r in step_results) / n
    avg_cpu_overlap = sum(r["cpu_overlap_ns"] for r in step_results) / n
    avg_cpu_non = sum(r["cpu_non_overlap_ns"] for r in step_results) / n

    gpu_idle = avg_wall - avg_gpu_busy
    exposed_ratio = (avg_cpu_non / avg_wall * 100) if avg_wall > 0 else 0
    gpu_util = (avg_gpu_busy / avg_wall * 100) if avg_wall > 0 else 0

    print(f"\n  Avg wall time:          {avg_wall/1e9:.4f}s")
    print(f"  Avg GPU busy:           {avg_gpu_busy/1e9:.4f}s  ({gpu_util:.1f}%)")
    print(f"  Avg GPU idle:           {gpu_idle/1e9:.4f}s  ({100-gpu_util:.1f}%)")
    print(f"  Avg CPU total:          {avg_cpu_total/1e9:.4f}s")
    print(f"  Avg CPU overlapped:     {avg_cpu_overlap/1e9:.4f}s  (hidden behind GPU)")
    print(f"  Avg CPU EXPOSED:        {avg_cpu_non/1e9:.4f}s  ({exposed_ratio:.2f}% of wall)")
    print(f"")
    print(f"  Interpretation: {exposed_ratio:.2f}% of wall time is CPU overhead")
    if exposed_ratio < 2:
        print(f"  → GPU-bound workload (excellent)")
    elif exposed_ratio < 10:
        print(f"  → Mild CPU overhead (acceptable)")
    else:
        print(f"  → Significant CPU bottleneck (investigate below)")

    # Aggregate per-API non-overlap stats
    api_agg = {}
    for r in step_results:
        for api_name, stats in r["top_non_overlap_apis"]:
            if api_name not in api_agg:
                api_agg[api_name] = {"non_overlap_ns": 0, "overlap_ns": 0, "count": 0}
            for k in ("non_overlap_ns", "overlap_ns", "count"):
                api_agg[api_name][k] += stats[k]

    ranked = sorted(api_agg.items(),
                    key=lambda x: x[1]["non_overlap_ns"], reverse=True)
    print(f"\n  Top CPU API bottlenecks (exposed, avg per step):")
    for api_name, stats in ranked[:8]:
        avg_exposed = stats["non_overlap_ns"] / n / 1e9
        if avg_exposed > 0.0001:
            avg_total = (stats["non_overlap_ns"] + stats["overlap_ns"]) / n / 1e9
            non_pct = (stats["non_overlap_ns"] / (stats["non_overlap_ns"] + stats["overlap_ns"]) * 100)
            print(f"    {api_name:45s}: exposed={avg_exposed:.4f}s  "
                  f"({non_pct:.0f}% of this API is exposed)  [{stats['count']//n} calls/step]")

    # ── 4. Per-phase breakdown ─────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"PER-PHASE EXPOSED CPU BREAKDOWN (Steps 1-{n})")
    print(f"{'='*70}")

    for phase_name in ["forward_and_loss", "backward", "optimizer"]:
        phase_results = []
        for step_text, step_start, step_end in stable_steps:
            cur.execute(
                "SELECT start, end FROM NVTX_EVENTS "
                "WHERE text = ? AND start >= ? AND end <= ?",
                (phase_name, step_start, step_end),
            )
            for phase_start, phase_end in cur.fetchall():
                r = analyze_range(cur, phase_start, phase_end,
                                  label=f"{step_text}/{phase_name}", top_n=5)
                phase_results.append(r)

        if not phase_results:
            continue

        pn = len(phase_results)
        avg_pwall = sum(r["wall_ns"] for r in phase_results) / pn
        avg_pgpu = sum(r["gpu_busy_ns"] for r in phase_results) / pn
        avg_pcpu = sum(r["cpu_total_ns"] for r in phase_results) / pn
        avg_pcpu_non = sum(r["cpu_non_overlap_ns"] for r in phase_results) / pn

        phase_exposed = (avg_pcpu_non / avg_pwall * 100) if avg_pwall > 0 else 0

        print(f"\n  {phase_name} ({pn} occurrences):")
        print(f"    Wall: {avg_pwall/1e9:.4f}s  "
              f"GPU busy: {avg_pgpu/1e9:.4f}s  "
              f"Exposed CPU: {avg_pcpu_non/1e9:.4f}s ({phase_exposed:.1f}%)")

        # Per-API within this phase
        phase_api = {}
        for r in phase_results:
            for api_name, stats in r["top_non_overlap_apis"]:
                if api_name not in phase_api:
                    phase_api[api_name] = {"non_overlap_ns": 0}
                phase_api[api_name]["non_overlap_ns"] += stats["non_overlap_ns"]

        ranked_phase = sorted(phase_api.items(),
                              key=lambda x: x[1]["non_overlap_ns"], reverse=True)
        if ranked_phase:
            print(f"    Top exposed CPU APIs in this phase:")
            for api_name, stats in ranked_phase[:3]:
                avg_api_exposed = stats["non_overlap_ns"] / pn / 1e9
                if avg_api_exposed > 0.0001:
                    print(f"      {api_name:45s}: {avg_api_exposed:.4f}s exposed")

    # ── 5. Idle gap analysis ───────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"GPU IDLE GAP ANALYSIS (Steps 1-{n})")
    print(f"{'='*70}")

    avg_idle_gaps = 0
    avg_idle_per_step = 0
    for step_text, step_start, step_end in stable_steps:
        cur.execute(
            "SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "WHERE start >= ? AND end <= ? ORDER BY start",
            (step_start, step_end),
        )
        intervals = [(r[0], r[1]) for r in cur.fetchall()]
        _, merged = merge_intervals(intervals)

        # Find idle gaps between merged GPU intervals
        for i in range(len(merged) - 1):
            gap = merged[i + 1][0] - merged[i][1]
            if gap > 1_000:  # >1μs
                avg_idle_gaps += 1
                avg_idle_per_step += gap

    avg_idle_gaps //= n
    avg_idle_per_step /= n

    print(f"\n  Avg GPU idle gaps:    {avg_idle_gaps} per step")
    print(f"  Avg total idle time:  {avg_idle_per_step/1e9:.4f}s per step")
    print(f"  Avg gap duration:     "
          f"{avg_idle_per_step/max(avg_idle_gaps,1)/1e6:.2f}μs per gap"
          if avg_idle_gaps > 0 else "")

    # ── 6. CPU context switch analysis (if available) ───────────────
    print(f"\n{'='*70}")
    print(f"CPU THREAD SCHEDULING (if cpuctxsw was collected)")
    print(f"{'='*70}")

    total_switches = 0
    for step_text, step_start, step_end in stable_steps:
        cs = analyze_context_switches(cur, step_start, step_end)
        if cs:
            total_switches += cs["switch_count"]

    if total_switches > 0:
        print(f"\n  Avg context switches: {total_switches // n} per step")
        print(f"  → Frequent thread switches can cause GPU idle gaps")
        print(f"  → Consider: MKL_NUM_THREADS, OMP_NUM_THREADS tuning")
        print(f"  → Or pin processes to specific CPU cores (taskset/numactl)")
    else:
        print(f"\n  No context switch data (add --cpuctxsw to nsys command)")

    # ── 7. Recommendations ─────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"RECOMMENDATIONS")
    print(f"{'='*70}")

    if exposed_ratio < 2:
        print(f"\n  GPU is the bottleneck ({gpu_util:.1f}% util). No CPU optimization needed.")
        print(f"  Focus on: kernel fusion, larger batch sizes, FP8 training.")
    else:
        print(f"\n  {exposed_ratio:.2f}% wall time is exposed CPU overhead.")
        if ranked:
            top_api = ranked[0]
            print(f"  Primary suspect: {top_api[0]} "
                  f"({top_api[1]['non_overlap_ns']/n/1e9:.4f}s exposed per step)")
        print(f"  Actions:")
        print(f"    1. Identify which CPU functions run in GPU idle gaps (use --sample=cpu)")
        print(f"    2. Check for unnecessary cudaSynchronize or cudaDeviceSynchronize calls")
        print(f"    3. Tune MKL_NUM_THREADS / OMP_NUM_THREADS to reduce thread contention")
        print(f"    4. Consider CUDA Graph to reduce per-kernel CPU launch overhead")
        print(f"    5. Profile with --backtrace to trace API calls to Python code")

    conn.close()
    print(f"\n{'='*70}")
    print(f"ANALYSIS COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
