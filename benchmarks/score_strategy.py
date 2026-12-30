"""Score same-checkpoint streaming strategies. Raw speech and hypotheses stay in data/."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from .compare import distance, normalize
    from .edges import align_with_matches
    from .realtime import DATA, audio
    from .score_manuscript import DIGITS, spoken
    from .score_preview import utterances, validate_clock
    from .score_realtime import ROOT, common, percentile, timeline, write_csv
    from .strategy import (
        FUSION_OUT,
        FUSION_POLICIES,
        FUSIONS,
        OUT,
        REVIEW_INPUTS,
        REVIEWS,
        SOURCES,
        WEIGHT_HASH,
        settings,
    )
else:
    from compare import distance, normalize
    from edges import align_with_matches
    from realtime import DATA, audio
    from score_manuscript import DIGITS, spoken
    from score_preview import utterances, validate_clock
    from score_realtime import ROOT, common, percentile, timeline, write_csv
    from strategy import (
        FUSION_OUT,
        FUSION_POLICIES,
        FUSIONS,
        OUT,
        REVIEW_INPUTS,
        REVIEWS,
        SOURCES,
        WEIGHT_HASH,
        settings,
    )

RESULTS = ROOT / "strategy"
DEFAULT_POLICIES = ("official2000", "stream200", "stream2000", "draft200")
REVIEW_POLICIES = ("draft200", "adaptive", "beam2", "beam3", "beam4")


def spoken_numbers(text):
    """Secondary sensitivity check only. Apply the same rules to both sides."""
    text = unicodedata.normalize("NFKC", text)
    years = re.sub(
        r"(?<!\d)[0-9]{4}(?=\s*年)",
        lambda m: "".join(DIGITS[int(i)] for i in m[0]),
        text,
    )
    return normalize(spoken(years))


def initials(rows, parts, source, policy, with_confirmation=False):
    """Use the identical final-prefix criterion as PREVIEW200, plus first correct appearance."""
    final, _, times = timeline(rows, 0)
    ref = "".join(t for _, _, t in parts)
    _, errors, matches = align_with_matches(ref, final)
    views = []
    committed = ""
    for row in rows:
        view = committed + normalize(row["text"])
        views.append((row["end_ms"], row["ready_ms"], common(final, view)))
        if row["final"]:
            committed = view

    result = []
    offset = 0
    for idx, (name, onset, text) in enumerate(parts):
        pos = matches.get(offset)
        offset += len(text)
        status, first, settled = "mismatch", None, None
        first_end = next(r["end_ms"] for r in rows if r["end_ms"] >= onset)
        extra = lag = None
        if pos is not None:
            stable_time = times[pos, 1]
            stable_end = next(end for end, ready, _ in views if ready == stable_time)
            if stable_end < onset:
                status = "before_voice"
            else:
                status = "matched"
                first = next(ready for end, ready, n in views if end >= onset and n > pos)
                first = round(first - onset, 2)
                settled = round(float(stable_time) - onset, 2)
                extra = round(stable_end - first_end, 2)
                lag = round(float(stable_time) - stable_end, 2)
                if not 0 <= first <= settled:
                    raise ValueError("Inconsistent display and stabilization order")
        result.append(
            dict(
                policy=policy,
                source=source,
                clip=name,
                stream_start=int(idx == 0),
                onset_ms=onset,
                status=status,
                first_correct_ms=first,
                first_settled_ms=settled,
                wait_chunk_ms=round(first_end - onset, 2),
                extra_audio_ms=extra,
                return_lag_ms=lag,
            )
        )
        if with_confirmation:
            confirmed = round(float(times[pos, 2]) - onset, 2) if status == "matched" else None
            if confirmed is not None and confirmed < settled:
                raise ValueError("Premature confirmation")
            result[-1]["first_confirmed_ms"] = confirmed
    return result, Counter(op for _, op in errors), len(ref)


def unpack(log, reviews=False, fusions=False):
    policy, source = log["policy"], log["source"]
    chunk = log["config"]["chunk_ms"]
    updates = []
    segment = None
    age = 0
    for r in log["rows"]:
        stats = r["stats"]
        if not stats:
            continue
        total = stats["cached_audio"] + stats["encoded_audio"] + stats["replayed_audio"]
        if policy.startswith("official"):
            frames = max(50, round(r["end_ms"] * 16) // 160)
            expected = (frames // 100) * 13 + (frames % 100 + 7) // 8
            if total != expected or stats["cached_audio"] or stats["replayed_audio"]:
                raise ValueError("Missing full audio history in cumulative baseline")
            if len(updates) < log["config"]["unfixed"] and stats["prefix_tokens"]:
                raise ValueError("Premature prefix")
        elif total > 312:
            raise ValueError("Bounded strategy exceeded its audio token budget")
        proposed = stats.get("draft_tokens", 0)
        accepted = stats.get("accepted_tokens", 0)
        if not (
            0 <= accepted <= proposed <= log["config"].get("draft_tokens", 0)
            and accepted <= stats["generated_tokens"]
        ):
            raise ValueError("Inconsistent draft counters")
        updates.append(
            dict(
                policy=policy,
                source=source,
                chunk_ms=chunk,
                end_ms=r["end_ms"],
                partial=int(r["end_ms"] % chunk != 0),
                wall_ms=round(r["ready_ms"] - r["sent_ms"], 3),
                compute_ms=stats["compute_ms"],
                queue_ms=round(r["sent_ms"] - r["packet_ms"], 3),
                lag_ms=round(r["ready_ms"] - r["end_ms"], 3),
                audio_tokens=total,
                encoded_audio=stats["encoded_audio"],
                prefix=stats["prefix_tokens"],
                generated=stats["generated_tokens"],
                proposed=proposed,
                accepted=accepted,
                capped=int(stats["limit_hit"]),
                **r["memory"],
            )
        )
        if reviews:
            updates[-1].update(review_counters(r, log["config"]))
        if fusions:
            if segment != r["segment"]:
                segment, age = r["segment"], 0
            updates[-1].update(fusion_counters(r, log["config"], age))
            age += 1
    return updates


def fusion_counters(row, config, age):
    stats = row["stats"]
    capacity = config["fusion_rounds"]
    info = stats.get("fusion")
    if bool(capacity) != bool(info) or stats["extra_rollback"] or stats["beam_searched"]:
        raise ValueError("Fusion benchmark must use fixed commitment without beam search")
    if not info:
        return dict(history=0, rows=0, matched=0, suggested=0, replaced=0, fusion_ms=0)
    eligible = 0
    if not stats["limit_hit"]:
        if row["final"]:
            eligible = stats["generated_tokens"]
        elif row["end_ms"] % config["commit_ms"] == 0:
            eligible = max(0, stats["generated_tokens"] - config["rollback_tokens"])
    if (
        info["rounds"] != min(age, capacity)
        or info["rows"] != stats["generated_tokens"]
        or not 0 <= info["matched"] <= eligible
        or (info["matched"] and info["rounds"] < 2)
        or not 0 <= info["changed"] <= info["proposed"] <= bool(info["matched"])
        or not 0 <= info["compute_ms"] <= stats["compute_ms"] + 0.01
    ):
        raise ValueError("Invalid cached history or fusion outside a confirmation")
    return dict(
        history=info["rounds"],
        rows=info["rows"],
        matched=info["matched"],
        suggested=int(info["proposed"]),
        replaced=int(info["changed"]),
        fusion_ms=info["compute_ms"],
    )


def fusion_summary(steps):
    proposals = [s for s in steps if s["suggested"]]
    return dict(
        max_history=max(s["history"] for s in steps),
        rows=sum(s["rows"] for s in steps),
        matched_positions=sum(s["matched"] for s in steps),
        matched_steps=sum(s["matched"] > 0 for s in steps),
        proposals=len(proposals),
        changes=sum(s["replaced"] for s in steps),
        late_proposals=sum(s["lag_ms"] > s["chunk_ms"] and not s["partial"] for s in proposals),
        proposal_p50_ms=percentile([s["fusion_ms"] for s in proposals]),
        proposal_p95_ms=percentile([s["fusion_ms"] for s in proposals], 95),
        tail_proposals=sum(s["partial"] for s in proposals),
    )


def review_counters(row, config):
    stats = row["stats"]
    confirm = row["end_ms"] % config["commit_ms"] == 0
    kind = "final" if row["final"] else "confirm" if confirm else "preview"
    extra = stats.get("extra_rollback", 0)
    searched = int(stats.get("beam_searched", False))
    changed = int(stats.get("beam_changed", False))
    cost = stats.get("beam_ms", 0)
    if (
        not 0 <= changed <= searched <= 1
        or not 0 <= extra <= min(4, config["rollback_tokens"])
        or (extra and (kind != "confirm" or not config["adaptive_rollback"]))
        or (searched and (kind == "preview" or config["beam_size"] < 2))
        or (not searched and cost)
        or not 0 <= cost <= stats["compute_ms"] + 0.01
    ):
        raise ValueError("Invalid local review timing or scope")
    return dict(kind=kind, extra_rollback=extra, searched=searched, changed=changed, beam_ms=cost)


def review_summary(steps):
    def group(rows):
        return dict(
            count=len(rows),
            late=sum(r["lag_ms"] > r["chunk_ms"] for r in rows),
            **{f"p{p}_ms": percentile([r["wall_ms"] for r in rows], p) for p in (50, 95, 99)},
        )

    full = [r for r in steps if not r["partial"]]
    searches = [r for r in full if r["searched"]]
    return dict(
        preview=group([r for r in full if r["kind"] == "preview"]),
        confirm=group([r for r in full if r["kind"] == "confirm"]),
        searched=group(searches),
        changes=sum(r["changed"] for r in searches),
        search_p50_ms=percentile([r["beam_ms"] for r in searches]),
        search_p95_ms=percentile([r["beam_ms"] for r in searches], 95),
        holds=sum(r["extra_rollback"] > 0 for r in full),
        extra_tokens=sum(r["extra_rollback"] for r in full),
        tail_searches=sum(r["searched"] for r in steps if r["partial"]),
    )


def cost_summary(updates, durations, handoff_ms):
    # Whole updates determine per-step latency. RTF includes tails and handoffs.
    full = [u for u in updates if not u["partial"]]
    head = [u["wall_ms"] for u in full if u["end_ms"] <= 30000]
    tail = [u["wall_ms"] for u in full if u["end_ms"] > durations[u["source"]] - 30000]
    elapsed = sum(u["wall_ms"] for u in updates) + handoff_ms
    wall = [u["wall_ms"] for u in full]
    streak = longest = 0
    source = None
    for u in full:
        if u["source"] != source:
            streak = 0
        source = u["source"]
        streak = streak + 1 if u["lag_ms"] > u["chunk_ms"] else 0
        longest = max(streak, longest)
    return dict(
        duration_s=sum(durations.values()) / 1000,
        full_steps=len(full),
        p50_ms=percentile(wall),
        p95_ms=percentile(wall, 95),
        p99_ms=percentile(wall, 99),
        mean_ms=round(float(np.mean(wall)), 2),
        max_ms=max(wall),
        head30_p50_ms=percentile(head),
        tail30_p50_ms=percentile(tail),
        lag_p95_ms=percentile([u["lag_ms"] for u in full], 95),
        lag_p99_ms=percentile([u["lag_ms"] for u in full], 99),
        lag_max_ms=max(u["lag_ms"] for u in full),
        longest_late=longest,
        max_queue_ms=max(u["queue_ms"] for u in full),
        late=sum(u["lag_ms"] > u["chunk_ms"] for u in full),
        rtf=round(elapsed / sum(durations.values()), 5),
        capped=sum(u["capped"] for u in updates),
        max_audio=max(u["audio_tokens"] for u in updates),
        encoded_audio=sum(u["encoded_audio"] for u in updates),
        generated=sum(u.get("generated", 0) for u in updates),
        proposed=sum(u.get("proposed", 0) for u in updates),
        accepted=sum(u.get("accepted", 0) for u in updates),
        mlx_peak_mib=max(u["mlx_peak_mib"] for u in updates),
        sampled_footprint_mib=max(u["footprint_mib"] for u in updates),
    )


def delay_summary(rows):
    return {
        "n": len(rows),
        **{
            f"{key}_p{p}_ms": percentile([r[f"first_{key}_ms"] for r in rows], p)
            for key in ("correct", "settled")
            for p in (50, 95)
        },
    }


def paired(onsets, policies):
    groups = {
        p: {
            (r["source"], r["clip"]): r
            for r in onsets
            if r["policy"] == p and r["status"] == "matched"
        }
        for p in policies
    }
    overlap = sorted(set.intersection(*(set(g) for g in groups.values())))
    paired_delays = {}
    for p, group in groups.items():
        rows = [group[k] for k in overlap]
        paired_delays[p] = delay_summary(rows)
        if rows:
            if "first_confirmed_ms" in rows[0]:
                for q in (50, 95):
                    paired_delays[p][f"confirmed_p{q}_ms"] = percentile(
                        [r["first_confirmed_ms"] for r in rows], q
                    )
            for field in ("wait_chunk_ms", "extra_audio_ms", "return_lag_ms", "first_settled_ms"):
                paired_delays[p]["mean_" + field] = round(
                    float(np.mean([r[field] for r in rows])), 2
                )
        if p != policies[0]:
            for key in ("correct", "settled"):
                delta = [
                    groups[policies[0]][k][f"first_{key}_ms"] - group[k][f"first_{key}_ms"]
                    for k in overlap
                ]
                paired_delays[p][f"median_{key}_saved_ms"] = percentile(delta)
                paired_delays[p][f"faster_{key}"] = sum(t > 0 for t in delta)
    return paired_delays


def stability(before, after):
    """Compare the actual user-visible replacement events on identical packet clocks."""
    comparison = {}
    for name, rows in [("baseline", before), ("verified", after)]:
        final, _, _ = timeline(rows, 0)
        visible = committed = ""
        changes = removed = 0
        for r in rows:
            new = committed + normalize(r["text"])
            count = len(visible) - common(visible, new)
            changes += int(count > 0)
            removed += count
            visible = new
            if r["final"]:
                committed = new
        if committed != final:
            raise ValueError("Incomplete timeline")
        comparison[name] = dict(retractions=changes, removed=removed)
    changed = confirmed = 0
    for a, b in zip(before, after, strict=True):
        if any(a[k] != b[k] for k in ("segment", "end_ms", "packet_ms", "final")):
            raise ValueError("Mismatched output schedules")
        changed += int(a["text"] != b["text"])
        confirmed += int(a["stable"] != b["stable"])
    finals = ["".join(r["text"] for r in rows if r["final"]) for rows in (before, after)]
    comparison.update(
        events=len(before),
        changed=changed,
        changed_stable=confirmed,
        identical_final=finals[0] == finals[1],
        edits=distance(*map(normalize, finals)),
    )
    return comparison


def score(directory=OUT, results=RESULTS, policies=DEFAULT_POLICIES, inputs=SOURCES):
    results.mkdir(exist_ok=True, parents=True)
    sources, onsets, measurements = [], [], []
    summary = dict(runs={}, pcm_sha256={})
    fusions = bool(set(FUSIONS).intersection(policies))
    reviews = fusions or bool(set(REVIEWS).intersection(policies))
    for policy in policies:
        durations, steps, handoff, initials_all = {}, [], 0, []
        errors, denominator = 0, 0
        spoken_edits = spoken_count = 0
        for source in inputs:
            log = json.loads((directory / f"{source}-{policy}.json").read_text())
            pcm = audio(source)
            digest = hashlib.sha256(pcm).hexdigest()
            if not policy.startswith("official"):
                log["config"].setdefault("draft_tokens", 0)
                log["config"].setdefault("beam_size", 1)
                log["config"].setdefault("adaptive_rollback", False)
                log["config"].setdefault("fusion_rounds", 0)
            if (
                log["config"] != json.loads(json.dumps(settings(policy)))
                or log["policy"] != policy
                or log["model"] != "mlx/metal/int8"
                or log["source"] != source
                or log["meta"]["model_sha256"] != WEIGHT_HASH
                or log["samples"] != len(pcm)
                or log["pcm_sha256"] != digest
            ):
                raise ValueError(f"Run mismatch: {policy}/{source}")
            summary["pcm_sha256"][source] = digest
            meta = {k: v for k, v in log["meta"].items() if k != "load_s"}
            if meta != summary.setdefault("environment", meta):
                raise ValueError("Inconsistent environment")
            durations[source] = duration = len(pcm) / 16
            validate_clock(log, duration)
            rows = log["rows"]
            if not rows[-1]["final"]:
                raise ValueError("Missing final result")
            updates = unpack(log, reviews, fusions)
            rollover = sum(r["ready_ms"] - r["sent_ms"] for r in rows if not r["stats"])
            steps.extend(updates)
            handoff += rollover
            info = dict(
                policy=policy,
                source=source,
                initial_mlx_mib=log["initial"]["mlx_mib"],
                finish_lag_ms=round(rows[-1]["ready_ms"] - duration, 2),
                **cost_summary(updates, {source: duration}, rollover),
            )
            parts = list(utterances(source)) if source != "lecture" else []
            points, edits, size = (
                initials(rows, parts, source, policy, reviews) if parts else ([], None, 0)
            )
            info.update(
                first_display_ms=next(
                    (
                        round(r["ready_ms"] - parts[0][1], 2)
                        for r in rows
                        if parts and r["end_ms"] >= parts[0][1] and normalize(r["text"])
                    ),
                    None,
                ),
                first_stream_settled_ms=points[0]["first_settled_ms"] if points else None,
                errors=edits.total() if size else None,
                ref=size or None,
                cer=round(edits.total() * 100 / size, 3) if size else None,
                sub=edits["S"] if size else None,
                ins=edits["I"] if size else None,
                delete=edits["D"] if size else None,
                **delay_summary([r for r in points if r["status"] == "matched"]),
            )
            if size:
                ref = (DATA / f"{source}.txt").read_text(encoding="utf-8")
                hypothesis = "".join(r["text"] for r in rows if r["final"])
                if distance(normalize(ref), normalize(hypothesis)) != edits.total():
                    raise ValueError("Alignment and CER disagree")
                alt = spoken_numbers(ref)
                info["spoken_ref"] = len(alt)
                info["spoken_errors"] = distance(alt, spoken_numbers(hypothesis))
                spoken_edits += info["spoken_errors"]
                spoken_count += len(alt)
                errors += edits.total()
                denominator += size
                initials_all.extend(points)
            sources.append(info)
        measurements.extend(steps)
        onsets.extend(initials_all)
        valid = [r for r in initials_all if r["status"] == "matched"]
        summary["runs"][policy] = dict(
            config=settings(policy),
            errors=errors if denominator else None,
            reference=denominator,
            cer=round(100 * errors / denominator, 3) if denominator else None,
            spoken_errors=spoken_edits if spoken_count else None,
            spoken_ref=spoken_count,
            spoken_cer=round(100 * spoken_edits / spoken_count, 3) if spoken_count else None,
            cost=cost_summary(steps, durations, handoff),
            onsets=len(initials_all),
            all_matched=delay_summary(valid),
            resuming=delay_summary([r for r in valid if not r["stream_start"]]),
            memory_above_initial_mib=round(
                max(
                    i["mlx_peak_mib"] - i["initial_mlx_mib"]
                    for i in sources
                    if i["policy"] == policy
                ),
                2,
            ),
        )
        if reviews:
            run = summary["runs"][policy]
            run["review"] = review_summary(steps)
            if fusions:
                run["fusion"] = fusion_summary(steps)
            for key, subset in (("old", SOURCES), ("new", ("fleurs3",))):
                data = [r for r in sources if r["policy"] == policy and r["source"] in subset]
                n = sum(r["ref"] or 0 for r in data)
                if n:
                    e = sum(r["errors"] or 0 for r in data)
                    run[key] = dict(errors=e, reference=n, cer=round(100 * e / n, 3))
    comparison = policies if reviews else policies[:2]
    summary["paired"] = paired(onsets, comparison)
    summary["paired_resuming"] = paired([r for r in onsets if not r["stream_start"]], comparison)
    if reviews:
        summary["paired_old"] = paired([r for r in onsets if r["source"] in SOURCES], policies)
        summary["paired_new"] = paired([r for r in onsets if r["source"] == "fleurs3"], policies)
    if fusions and "draft200" in policies:
        summary["versus_greedy"] = {}
        for source in inputs:
            raw = json.loads((directory / f"{source}-draft200.json").read_text())["rows"]
            summary["versus_greedy"][source] = {
                p: stability(
                    raw, json.loads((directory / f"{source}-{p}.json").read_text())["rows"]
                )
                for p in policies
                if p in FUSIONS
            }
    if set(DEFAULT_POLICIES[:3]).issubset(policies):
        summary["matched_cadence"] = paired(onsets, ["official2000", "stream2000"])
        summary["all_three"] = paired(onsets, DEFAULT_POLICIES[:3])
    if {"stream200", "draft200"}.issubset(policies):
        summary["paired_draft"] = paired(onsets, ["stream200", "draft200"])
        summary["stability"] = {
            s: stability(
                *[
                    json.loads((directory / f"{s}-{p}.json").read_text())["rows"]
                    for p in ("stream200", "draft200")
                ]
            )
            for s in inputs
        }
    write_csv(results / "sources.csv", sources)
    write_csv(results / "updates.csv", measurements)
    write_csv(results / "onsets.csv", onsets)
    (results / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path)
    p.add_argument("--results", type=Path)
    p.add_argument("--inputs", nargs="+", choices=REVIEW_INPUTS)
    experiment = p.add_mutually_exclusive_group()
    experiment.add_argument(
        "--fusions", action="store_true", help="Compare 3, 4 and 5 past updates"
    )
    experiment.add_argument(
        "--reviews", action="store_true", help="Compare adaptive rollback and beam sizes"
    )
    p.add_argument("--policies", nargs="+")
    args = p.parse_args()
    if args.inputs and not args.results:
        p.error("Supply --results for a separate set of inputs")
    if args.fusions:
        directory, results, policies, inputs = (
            FUSION_OUT,
            ROOT / "fusion",
            FUSION_POLICIES,
            REVIEW_INPUTS,
        )
    elif args.reviews:
        directory, results, policies, inputs = OUT, ROOT / "beam", REVIEW_POLICIES, REVIEW_INPUTS
    else:
        directory, results, policies, inputs = OUT, RESULTS, DEFAULT_POLICIES, SOURCES
    metrics = score(
        args.directory or directory,
        args.results or results,
        args.policies or policies,
        args.inputs or inputs,
    )
    for name, values in metrics["runs"].items():
        print(name, values["cer"], values["all_matched"], values["cost"])
    print("Paired", metrics["paired"])
