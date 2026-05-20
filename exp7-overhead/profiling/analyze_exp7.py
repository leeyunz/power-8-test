"""
Exp6 Profiling Analysis: CPU vs GPU Overhead for GA Training
"""
import sqlite3
import bisect

DB = "deepseek_moe_ga_exp7.sqlite"

conn = sqlite3.connect(DB)
cur = conn.cursor()

# ── 1. NVTX Events: locate step boundaries ──────────────────────
cur.execute("SELECT text, start, end FROM NVTX_EVENTS WHERE text LIKE 'step_%' ORDER BY start")
step_ranges = cur.fetchall()
print(f"Found {len(step_ranges)} step NVTX markers")

stable_steps = [(text, start, end) for text, start, end in step_ranges
                if text in [f"step_{i}" for i in range(1, 11)]]
print(f"Using {len(stable_steps)} stable steps: {[s[0] for s in stable_steps]}")

# ── Helper: join nameId → StringIds ─────────────────────────────
API_JOIN = """
    SELECT s.value, SUM(r.end-r.start), COUNT(*)
    FROM CUPTI_ACTIVITY_KIND_RUNTIME r
    JOIN StringIds s ON r.nameId = s.id
    WHERE r.start >= ? AND r.end <= ?
    GROUP BY s.id
    ORDER BY SUM(r.end-r.start) DESC
"""

# ── 2. CPU vs GPU per step ──────────────────────────────────────
print(f"\n{'='*70}")
print("CPU vs GPU OVERHEAD PER STEP")
print(f"{'='*70}")

for step_text, step_start, step_end in stable_steps:
    step_ns = step_end - step_start

    cur.execute(API_JOIN, (step_start, step_end))
    cpu_apis = cur.fetchall()
    cpu_total_ns = sum(row[1] for row in cpu_apis)

    cur.execute("SELECT SUM(end-start), COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? AND end <= ?",
                (step_start, step_end))
    gpu_row = cur.fetchone()
    gpu_total_ns = gpu_row[0] if gpu_row and gpu_row[0] else 0

    total = cpu_total_ns + gpu_total_ns
    print(f"\n  {step_text}: wall={step_ns/1e9:.3f}s")
    print(f"    CPU Runtime API: {cpu_total_ns/1e9:.3f}s ({cpu_total_ns/total*100:.1f}%)")
    print(f"    GPU Kernels:     {gpu_total_ns/1e9:.3f}s ({gpu_total_ns/total*100:.1f}%)")
    print(f"    Top CPU APIs:")
    for api_name, total_ns, count in cpu_apis[:6]:
        # Shorten API names for readability
        short = api_name.replace("_v3020","").replace("_v7000","").replace("_v10000","").replace("_v11010","").replace("_v10010","").replace("_v12000","").replace("_v5050","").replace("_v2","")
        print(f"      {short:40s}: {total_ns/1e9:.4f}s ({total_ns/cpu_total_ns*100:.1f}%) [{count} calls]")

# ── 3. Aggregate average ────────────────────────────────────────
print(f"\n{'='*70}")
print("AGGREGATE (Steps 1-10 Average)")
print(f"{'='*70}")

cpu_totals = {}
gpu_total_all = 0
wall_total = 0

for step_text, step_start, step_end in stable_steps:
    wall_total += (step_end - step_start)

    cur.execute(API_JOIN, (step_start, step_end))
    for name, total_ns, count in cur.fetchall():
        if name not in cpu_totals:
            cpu_totals[name] = {"time_ns": 0, "count": 0}
        cpu_totals[name]["time_ns"] += total_ns
        cpu_totals[name]["count"] += count

    cur.execute("SELECT SUM(end-start) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? AND end <= ?",
                (step_start, step_end))
    row = cur.fetchone()
    if row and row[0]:
        gpu_total_all += row[0]

n = len(stable_steps)
avg_wall = wall_total / n / 1e9
avg_cpu = sum(v["time_ns"] for v in cpu_totals.values()) / n / 1e9
avg_gpu = gpu_total_all / n / 1e9
total_avg = avg_cpu + avg_gpu

print(f"\n  Avg wall-clock:       {avg_wall:.3f}s/step")
print(f"  Avg CPU Runtime API:  {avg_cpu:.3f}s ({avg_cpu/total_avg*100:.1f}%)")
print(f"  Avg GPU Kernels:      {avg_gpu:.3f}s ({avg_gpu/total_avg*100:.1f}%)")

print(f"\n  CPU API Breakdown (avg per step):")
sorted_apis = sorted(cpu_totals.items(), key=lambda x: x[1]["time_ns"], reverse=True)
for name, data in sorted_apis[:8]:
    short = name.replace("_v3020","").replace("_v7000","").replace("_v10000","").replace("_v11010","").replace("_v10010","").replace("_v12000","").replace("_v5050","").replace("_v2","")
    avg_t = data["time_ns"] / n / 1e9
    avg_c = data["count"] / n
    print(f"    {short:40s}: {avg_t:.4f}s ({avg_t/avg_cpu*100:.1f}%) [{avg_c:.0f} calls]")

# ── 4. Per-phase breakdown ──────────────────────────────────────
print(f"\n{'='*70}")
print("PER-PHASE BREAKDOWN (Steps 1-10 Average)")
print(f"{'='*70}")

for phase_name in ["forward_and_loss", "backward", "optimizer"]:
    phase_cpu_ns = 0
    phase_gpu_ns = 0
    phase_count = 0

    for step_text, step_start, step_end in stable_steps:
        cur.execute("SELECT start, end FROM NVTX_EVENTS WHERE text = ? AND start >= ? AND end <= ?",
                    (phase_name, step_start, step_end))
        for phase_start, phase_end in cur.fetchall():
            phase_count += 1

            cur.execute("SELECT SUM(end-start) FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start >= ? AND end <= ?",
                        (phase_start, phase_end))
            row = cur.fetchone()
            if row and row[0]:
                phase_cpu_ns += row[0]

            cur.execute("SELECT SUM(end-start) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? AND end <= ?",
                        (phase_start, phase_end))
            row = cur.fetchone()
            if row and row[0]:
                phase_gpu_ns += row[0]

    if phase_count > 0:
        avg_cpu_phase = phase_cpu_ns / phase_count / 1e9
        avg_gpu_phase = phase_gpu_ns / phase_count / 1e9
        per_step = phase_count // n
        print(f"\n  {phase_name} ({per_step} per step, avg per occurrence):")
        print(f"    CPU: {avg_cpu_phase:.4f}s, GPU: {avg_gpu_phase:.4f}s")
        print(f"    CPU/step: {avg_cpu_phase*per_step:.4f}s, GPU/step: {avg_gpu_phase*per_step:.4f}s")

# ── 5. Overlap analysis ─────────────────────────────────────────
print(f"\n{'='*70}")
print("CPU-GPU OVERLAP ANALYSIS (Steps 1-10 Average)")
print(f"{'='*70}")

overlap_total_ns = 0
non_overlap_total_ns = 0
overlap_by_api = {}

for step_text, step_start, step_end in stable_steps:
    cur.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? AND end <= ? ORDER BY start",
                (step_start, step_end))
    gpu_intervals = [(r[0], r[1]) for r in cur.fetchall()]

    # Merge GPU intervals
    merged_gpu = []
    for s, e in gpu_intervals:
        if merged_gpu and s <= merged_gpu[-1][1]:
            merged_gpu[-1] = (merged_gpu[-1][0], max(merged_gpu[-1][1], e))
        else:
            merged_gpu.append((s, e))

    gpu_ends_list = [iv[1] for iv in merged_gpu]

    cur.execute("""
        SELECT r.start, r.end, s.value
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON r.nameId = s.id
        WHERE r.start >= ? AND r.end <= ?
    """, (step_start, step_end))

    for cpu_start, cpu_end, api_name in cur.fetchall():
        idx = bisect.bisect_right(gpu_ends_list, cpu_start)
        overlaps = False
        for check_idx in [idx - 1, idx]:
            if 0 <= check_idx < len(merged_gpu):
                gs, ge = merged_gpu[check_idx]
                if cpu_start < ge and cpu_end > gs:
                    overlaps = True
                    break

        duration = cpu_end - cpu_start
        short_name = api_name.split("_v")[0]  # Strip version suffix
        if short_name not in overlap_by_api:
            overlap_by_api[short_name] = {"overlap": 0, "non_overlap": 0}

        if overlaps:
            overlap_total_ns += duration
            overlap_by_api[short_name]["overlap"] += duration
        else:
            non_overlap_total_ns += duration
            overlap_by_api[short_name]["non_overlap"] += duration

avg_overlap = overlap_total_ns / n / 1e9
avg_non_overlap = non_overlap_total_ns / n / 1e9
total_cpu_for_overlap = avg_overlap + avg_non_overlap

print(f"\n  CPU overlapping GPU:    {avg_overlap:.4f}s ({avg_overlap/total_cpu_for_overlap*100:.2f}%)")
print(f"  CPU non-overlapping:    {avg_non_overlap:.4f}s ({avg_non_overlap/total_cpu_for_overlap*100:.2f}%)")

# GPU busy time
gpu_busy_ns = 0
for step_text, step_start, step_end in stable_steps:
    cur.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? AND end <= ? ORDER BY start",
                (step_start, step_end))
    intervals = [(r[0], r[1]) for r in cur.fetchall()]
    merged = []
    for s, e in intervals:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    for s, e in merged:
        gpu_busy_ns += (e - s)

avg_gpu_busy = gpu_busy_ns / n / 1e9
print(f"  GPU busy (merged):      {avg_gpu_busy:.4f}s")
print(f"  GPU utilization:        {avg_gpu_busy/avg_wall*100:.1f}%")

print(f"\n  Per-API overlap breakdown:")
for api_name in sorted(overlap_by_api, key=lambda x: overlap_by_api[x]["overlap"] + overlap_by_api[x]["non_overlap"], reverse=True)[:8]:
    d = overlap_by_api[api_name]
    ov = d["overlap"] / n / 1e9
    nov = d["non_overlap"] / n / 1e9
    total_api = ov + nov
    if total_api > 0.001:
        print(f"    {api_name:40s}: overlap={ov:.4f}s, non-overlap={nov:.4f}s ({nov/total_api*100:.1f}% non-overlap)")

conn.close()
print(f"\n{'='*70}")
print("ANALYSIS COMPLETE")
print(f"{'='*70}")
