"""Merge the baseline stress-test shards and write the combined summary, tables and analysis.

Run:  .venv/Scripts/python scripts/stress_merge.py
Reads  data/results/stress_greedy_grid*.jsonl, stress_greedy_nasa.jsonl, stress_greedy_real2_*.jsonl,
       stress_beam_subset.jsonl, stress_beam_subset_real2.jsonl, real2_selection.json
Writes data/results/stress_baseline_merged.json   per (condition, route, dataset) summary
       data/results/stress_baseline_tables.md     markdown tables
       data/results/stress_baseline_analysis.txt  ladders, greedy vs beam, multi-face split
Rows are de-duplicated on (clip, condition, route); the last file read wins.
"""
import importlib.util
import json
import sys
from pathlib import Path

LIPS = Path(__file__).resolve().parents[1]
RES = LIPS / "data" / "results"
sys.path.insert(0, str(LIPS / "src"))
_spec = importlib.util.spec_from_file_location("stress_test", LIPS / "scripts" / "stress_test.py")
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)
from scribelake_lips.evaluate.wer import Normaliser, score_pair  # noqa: E402

DS = ["grid", "nasa", "real2_540"]
ALT = Normaliser(digits_to_words=True)


def load(files):
    rows = {}
    for f in files:
        if f.exists():
            rows.update(st.read_done(f))
    return rows


def fmt(x, d=3):
    return "" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def ci(e, key):
    v = e.get(key)
    return "" if not v else f"{v[0]:.3f}-{v[1]:.3f}"


def table(summary, datasets, conds=None):
    out = ["| condition | route | dataset | clips run | mouth px | eye px | visible | face found | "
           "self-disagree (95%) | WER (95%) | words | confidence | cosine |", "|" + "---|" * 13]
    for s in summary.values():
        if conds and s["condition"] not in conds:
            continue
        for ds in datasets:
            e = s.get(ds)
            if not e or not e.get("clips_run"):
                continue
            sd = f"{fmt(e.get('self_disagreement'))} ({ci(e, 'self_disagreement_95')})" if e.get("self_disagreement") is not None else ""
            w = f"{fmt(e.get('wer'))} ({ci(e, 'wer_95')})" if e.get("wer") is not None else ""
            out.append(f"| {s['condition']} | {s['route']} | {ds} | {e['clips_run']}/{e['clips']} | "
                       f"{fmt(e.get('mouth_px_median'), 1)} | {fmt(e.get('eye_px_median'), 1)} | {fmt(e.get('visible_mean'))} | "
                       f"{fmt(e.get('face_found'))} | {sd} | {w} | {e.get('ref_words', '')} | {fmt(e.get('confidence'))} | "
                       f"{fmt(e.get('cosine'))} |")
    return "\n".join(out)


def analysis(G, greedy, beam):
    L = []

    def get(c, r, ds, k):
        return (G.get(f"{c}|{r}", {}).get(ds) or {}).get(k)

    L.append("## Distance ladder (self-disagreement / WER / face found / eye px / clips run)")
    for ds in DS:
        for r in ["detector", "oracle"]:
            parts = []
            for c in ["clean", "distance_40px", "distance_25px", "distance_15px", "distance_10px"]:
                if get(c, r, ds, "self_disagreement") is None:
                    continue
                parts.append(f"{c}: sd {get(c, r, ds, 'self_disagreement'):.3f} wer {get(c, r, ds, 'wer'):.3f} "
                             f"face {get(c, r, ds, 'face_found'):.3f} eye {get(c, r, ds, 'eye_px_median'):.1f} "
                             f"n {get(c, r, ds, 'clips_run')}")
            L.append(f"{ds} {r}: " + " | ".join(parts))
    L.append("\n## Occlusion ladders (detector / oracle self-disagreement)")
    for fam, levels in [("block_left", [25, 50, 75, 90, 100]), ("block_bottom", [50, 75]),
                        ("blob", [25, 50, 75, 90]), ("window1s", [75, 100]), ("block_big", [100])]:
        for ds in DS:
            row = []
            for lv in levels:
                c = f"{fam}_{lv}"
                d, o = get(c, "detector", ds, "self_disagreement"), get(c, "oracle", ds, "self_disagreement")
                if d is not None:
                    row.append(f"{lv}: {d:.3f}/{'' if o is None else f'{o:.3f}'}")
            if row:
                L.append(f"{fam} {ds}: " + " | ".join(row))
    for title, conds in [("Frame drops, random vs burst", ["drop_10", "burst_10", "drop_30", "burst_30", "gap1s"]),
                         ("Picture quality", ["blur_0.05", "blur_0.1", "blur_0.2", "jpeg_q20", "jpeg_q10",
                                              "h264_crf35", "h264_crf45"])]:
        L.append(f"\n## {title} (detector self-disagreement)")
        for ds in DS:
            row = [f"{c}: {get(c, 'detector', ds, 'self_disagreement'):.3f}" for c in conds
                   if get(c, "detector", ds, "self_disagreement") is not None]
            if row:
                L.append(ds + " " + " | ".join(row))
    L.append("\n## Greedy vs beam (same clip, condition, detector route)")
    for ds in ["grid", "real2_540"]:
        n = same = err = ref = 0
        per = {}
        for k, b in beam.items():
            g = greedy.get(k)
            if b.get("skipped") or b["dataset"] != ds or not g or g.get("skipped"):
                continue
            n += 1
            s = score_pair(b["hyp"], g["hyp"], ALT)
            same += s["errors"] == 0
            err += s["errors"]
            ref += s["ref_words"]
            p = per.setdefault(b["condition"], [[], []])
            p[0].append(b.get("self_wer"))
            p[1].append(g.get("self_wer"))
        if n:
            L.append(f"{ds}: pairs {n}, identical text {same} ({same / n:.3f}), "
                     f"greedy-vs-beam word difference {err}/{ref} = {err / max(ref, 1):.3f}")
        for c, (bb, gg) in per.items():
            bv, gv = [x for x in bb if x is not None], [x for x in gg if x is not None]
            if bv and gv:
                L.append(f"   {c}: mean self-disagreement beam {sum(bv) / len(bv):.3f} vs greedy "
                         f"{sum(gv) / len(gv):.3f} (n {len(bv)})")
    sel_path = RES / "real2_selection.json"
    if sel_path.exists():
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        multi = {f"real2_540/{u}" for u in sel["multi_face"]}
        rows = [r for r in greedy.values() if r["dataset"] == "real2_540"]
        L.append("\n## real2_540 multi-face (>=0.5) vs single-face, detector route")
        for grp, test in [("multi", lambda r: r["clip"] in multi), ("single", lambda r: r["clip"] not in multi)]:
            s = st.summarise_rows([r for r in rows if test(r)])
            out = []
            for c in ["clean", "distance_25px", "distance_15px", "block_left_50", "blob_50"]:
                e = s.get(f"{c}|detector", {}).get("real2_540") or {}
                if e.get("clips_run"):
                    out.append(f"{c}: n {e['clips_run']} wer {e.get('wer', float('nan')):.3f} "
                               f"sd {e.get('self_disagreement', 0):.3f}")
            L.append(grp + " " + " | ".join(out))
    return "\n".join(L)


def main():
    greedy_files = (sorted(RES.glob("stress_greedy_grid*.jsonl")) + [RES / "stress_greedy_nasa.jsonl"]
                    + sorted(RES.glob("stress_greedy_real2_*.jsonl")))
    beam_files = [RES / "stress_beam_subset.jsonl", RES / "stress_beam_subset_real2.jsonl"]
    greedy, beam = load(greedy_files), load(beam_files)
    G, B = st.summarise_rows(list(greedy.values())), st.summarise_rows(list(beam.values()))
    by_ds = {}
    for r in greedy.values():
        by_ds.setdefault(r["dataset"], set()).add(r["clip"])
    merged = {"what": "baseline stress test, unchanged model, merged shards",
              "greedy_files": [f.name for f in greedy_files if f.exists()],
              "beam_files": [f.name for f in beam_files if f.exists()],
              "clips_per_dataset": {k: len(v) for k, v in sorted(by_ds.items())},
              "rows_greedy": len(greedy), "rows_beam": len(beam),
              "seconds_total_greedy": sum(r.get("seconds", 0) for r in greedy.values()),
              "seconds_total_beam": sum(r.get("seconds", 0) for r in beam.values()),
              "greedy": G, "beam": B}
    (RES / "stress_baseline_merged.json").write_text(json.dumps(merged, indent=1), encoding="utf-8")
    beam_clips = {b["clip"] for b in beam.values()}
    same = st.summarise_rows([r for r in greedy.values() if r["clip"] in beam_clips and r["route"] == "detector"])
    head = (f"clips per dataset: {merged['clips_per_dataset']}; greedy rows {len(greedy)}, beam rows {len(beam)}; "
            f"summed run time greedy {merged['seconds_total_greedy']:.0f} s, beam {merged['seconds_total_beam']:.0f} s")
    md = [head, "", "## Greedy", table(G, DS), "", "## Beam check", table(B, ["grid", "real2_540"]), "",
          "## Greedy on the beam-check clips", table(same, ["grid", "real2_540"], conds=set(st.BEAM_SUBSET))]
    (RES / "stress_baseline_tables.md").write_text("\n".join(md), encoding="utf-8")
    an = head + "\n\n" + analysis(G, greedy, beam)
    (RES / "stress_baseline_analysis.txt").write_text(an, encoding="utf-8")
    print(an)


if __name__ == "__main__":
    main()
