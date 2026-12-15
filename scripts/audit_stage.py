"""Stage-by-stage checkpoint runner and second-by-second cinema audit CLI.

Usage examples:
  python -u scripts/audit_stage.py --video movie.mp4 --source-lang te --stop-after-stage 2
  python -u scripts/audit_stage.py --video movie.mp4 --source-lang te --resume-from-stage 2 --stop-after-stage 4
  python -u scripts/audit_stage.py --video movie.mp4 --source-lang te --target-lang hi --resume-from-stage 3 --stop-after-stage 3 --commercial-safe-only
  python -u scripts/audit_stage.py --video movie.mp4 --source-lang ja --use-t4-worker --verify-with-gemini
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.stage_checkpoints import (  # noqa: E402
    StageCheckpointManager,
    compute_video_hash,
    find_uncovered_speech_gaps,
    get_checkpoint_dir,
)


def _fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


def _print_stage1_summary(st1: dict[str, Any], ckpt_dir: Path) -> None:
    tel = st1.get("telemetry") or {}
    tag = "CACHED (Stage 1 reused)" if st1.get("cache_hit") else "FRESH RUN"
    print(f"\n=== STAGE 1: STEM SEPARATION [{tag}] ===")
    print(f"Checkpoint Dir : {ckpt_dir}")
    print(f"Backend        : {st1.get('separation_backend')} (bypass={st1.get('bypassed_separation')})")
    print(f"Duration       : {float(st1.get('duration_sec', 0.0)):.2f}s")
    print(
        f"RMS Telemetry  : orig={tel.get('orig_rms_db')} dB | dlg={tel.get('dialogue_rms_db')} dB | "
        f"mus={tel.get('music_rms_db')} dB | sfx={tel.get('effects_rms_db')} dB"
    )


def _print_audit_table(
    st1: dict[str, Any],
    st2: dict[str, Any] | None = None,
    st4: dict[str, Any] | None = None,
) -> None:
    if st2 is None:
        return
    speech_segs = list(st2.get("speech_segments") or [])
    sing_zones = list(st2.get("locked_singing_zones") or [])
    bgm_gaps = list(st2.get("locked_bgm_gaps") or [])

    st4_by_id: dict[str, dict[str, Any]] = {}
    st4_rows: list[dict[str, Any]] = []
    if st4 is not None:
        st4_rows = list(st4.get("segments") or [])
        st4_by_id = {str(r["id"]): r for r in st4_rows if "id" in r}

    print(f"\n=== STAGE 2 TIMELINE ({st2.get('classifier_backend', '')}) ===")
    if st4 is not None:
        print(
            f"Stage 4 ASR    : lang={st4.get('source_language')} | backend={st4.get('asr_backend')} | "
            f"lines={len(st4_rows)}"
        )

    rows: list[tuple[float, str]] = []
    if st4_rows:
        for seg in st4_rows:
            s_t = float(seg.get("start_s", 0.0))
            e_t = float(seg.get("end_s", 0.0))
            rs_t = float(seg.get("refined_start_s", s_t))
            re_t = float(seg.get("refined_end_s", e_t))
            dur = max(0.0, re_t - rs_t)
            delta_ms = int(round((rs_t - s_t) * 1000.0))
            words = seg.get("words") or []
            word_delta = (
                f"{int(round((float(words[0]['start_s']) - s_t) * 1000.0)):+d}ms"
                if words
                else f"{delta_ms:+d}ms"
            )
            warn = " [HALLUCINATION_WARNING: " + str(seg.get("warning_reason")) + "]" if seg.get("hallucination_warning") else ""
            txt = (seg.get("source_text") or "").strip() or "<EMPTY>"
            rows.append(
                (
                    rs_t,
                    f"SPEECH   | {_fmt_time(rs_t)} -> {_fmt_time(re_t)} ({dur:4.2f}s) | "
                    f"onset_d={word_delta:>6s} | nsp={float(seg.get('no_speech_prob', 0.0)):.2f} | "
                    f"{seg.get('asr_backend', '-')} | {txt}{warn}",
                )
            )
    else:
        for seg in speech_segs:
            s_t = float(seg.get("start_s", 0.0))
            e_t = float(seg.get("end_s", 0.0))
            m4 = st4_by_id.get(str(seg.get("id")))
            txt = (m4.get("source_text") if m4 else "") or f"(rms={seg.get('onset_rms_db', -96):.1f}dB peak={seg.get('peak_rms_db', -96):.1f}dB)"
            rows.append(
                (
                    s_t,
                    f"SPEECH   | {_fmt_time(s_t)} -> {_fmt_time(e_t)} ({max(0.0, e_t - s_t):4.2f}s) | "
                    f"src={seg.get('source', 'vad')} | {txt}",
                )
            )

    for z in sing_zones:
        s_t = float(z.get("start_s", 0.0))
        e_t = float(z.get("end_s", 0.0))
        rows.append(
            (
                s_t,
                f"SONG/LOCK| {_fmt_time(s_t)} -> {_fmt_time(e_t)} ({max(0.0, e_t - s_t):4.2f}s) | "
                f"sing_prob={float(z.get('max_singing_prob', 0.0)):.2f} | {z.get('reason', 'LOCKED_SONG')}",
            )
        )

    for g in bgm_gaps:
        s_t = float(g.get("start_s", 0.0))
        e_t = float(g.get("end_s", 0.0))
        rows.append(
            (
                s_t,
                f"BGM/SFX  | {_fmt_time(s_t)} -> {_fmt_time(e_t)} ({max(0.0, e_t - s_t):4.2f}s) | "
                f"{g.get('segment_type', 'music').upper()} ({g.get('reason', 'music_bed')})",
            )
        )

    rows.sort(key=lambda r: r[0])
    print("-" * 116)
    for _, line in rows:
        print(line)
    print("-" * 116)

    dlg_wav = Path(st1["stage1_dialogue_wav"])
    uncovered = find_uncovered_speech_gaps(
        dlg_wav, speech_segs, sing_zones, min_gap_sec=1.0, min_rms_db=-32.0
    )
    if uncovered:
        print(f"UNCOVERED NON-SILENT SPEECH GAPS (>=1.0s, >-32 dBFS): {len(uncovered)}")
        for ug in uncovered:
            print(
                f"  GAP!   | {_fmt_time(ug['start_s'])} -> {_fmt_time(ug['end_s'])} "
                f"({ug['duration_s']:.2f}s) | peak_rms={ug['peak_rms_db']:.1f} dBFS"
            )
    else:
        print("UNCOVERED NON-SILENT SPEECH GAPS (>=1.0s, >-32 dBFS): NONE (100% covered/locked)")


def _print_stage3_summary(
    st1: dict[str, Any],
    st2: dict[str, Any],
    st3: dict[str, Any],
    st4: dict[str, Any],
) -> None:
    chars = list(st3.get("characters") or [])
    turns = list(st3.get("turns") or [])
    sing_zones = list(st2.get("locked_singing_zones") or [])

    print(
        f"\n=== STAGE 3 CAST ROSTER ({st3.get('diarization_backend', '-')}, "
        f"{st3.get('visual_backend', '-')}, commercial_safe_only={st3.get('commercial_safe_only')}) ==="
    )
    print(f"Stage 4 Lang   : {st4.get('source_language')} -> Target={st3.get('target_language')} | Speakers={len(chars)} | Turns={len(turns)}")
    print("-" * 116)
    print(
        f"{'SPEAKER':<12} | {'GENDER':<6} | {'AGE_BAND':<12} | {'TIMBRE':<16} | "
        f"{'LOCKED_ARTIST_ID':<28} | {'SAFE':<5} | {'REF(s/SNR)':<13} | {'TURNS':<5}"
    )
    print("-" * 116)
    for c in chars:
        ref_stat = f"{float(c.get('ref_duration_s', 0.0)):4.2f}s/{float(c.get('ref_snr_db', 0.0)):4.1f}dB"
        print(
            f"{str(c.get('speaker_id', '')):<12} | {str(c.get('gender', '')):<6} | "
            f"{str(c.get('age_band', '')):<12} | {str(c.get('timbre_profile', '')):<16} | "
            f"{str(c.get('locked_artist_id') or '-'):<28} | "
            f"{str(bool(c.get('locked_artist_commercial_safe', False))):<5} | "
            f"{ref_stat:<13} | {int(c.get('turn_count', 0)):<5}"
        )
    print("-" * 116)

    print("\n=== STAGE 3 SPEAKER-ASSIGNED TIMELINE ===")
    rows: list[tuple[float, str]] = []
    for t in turns:
        ts = float(t.get("start_s", 0.0))
        te = float(t.get("end_s", 0.0))
        dur = max(0.0, te - ts)
        tag = "VO" if t.get("is_voiceover") else str(t.get("visual_face_id") or "FACE")
        split_note = f" | SPLIT({t.get('split_from_segment_id')})" if t.get("split_from_segment_id") else ""
        txt = str(t.get("source_text") or "").strip() or "<EMPTY>"
        rows.append(
            (
                ts,
                f"TURN     | {_fmt_time(ts)} -> {_fmt_time(te)} ({dur:4.2f}s) | "
                f"{str(t.get('speaker_id', '-')):<10} | {str(t.get('gender', ''))}/{str(t.get('age_band', '')):<12} | "
                f"{tag:<7}{split_note} | {txt}",
            )
        )
    for z in sing_zones:
        zs = float(z.get("start_s", 0.0))
        ze = float(z.get("end_s", 0.0))
        rows.append(
            (
                zs,
                f"SONG/LOCK| {_fmt_time(zs)} -> {_fmt_time(ze)} ({max(0.0, ze - zs):4.2f}s) | "
                f"sing_prob={float(z.get('max_singing_prob', 0.0)):.2f} | {z.get('reason', 'LOCKED_SONG')}",
            )
        )
    rows.sort(key=lambda r: r[0])
    print("-" * 116)
    for _, line in rows:
        print(line)
    print("-" * 116)


def main() -> int:
    parser = argparse.ArgumentParser(description="DubForge v2.5 Stage-by-Stage Checkpoint Audit CLI")
    parser.add_argument("--video", required=True, help="Path to source video/audio file")
    parser.add_argument("--source-lang", default="auto", help="ISO source language code (te, hi, kn, ta, en, ja, auto)")
    parser.add_argument("--target-lang", default="hi", help="Target dubbing language code (default: hi)")
    parser.add_argument("--stop-after-stage", type=int, default=4, choices=[1, 2, 3, 4], help="Stop cleanly after Stage 1, 2, 3, or 4")
    parser.add_argument(
        "--resume-from-stage",
        type=int,
        default=None,
        choices=[1, 2, 3, 4],
        help="Optional stage to force re-run from (e.g., 3 reuses cached Stage 1, 2 & 4)",
    )
    parser.add_argument("--asr-mode", default="whisper_large_v3", help="whisper_large_v3 | gemini_cinema | fast_small")
    parser.add_argument("--use-t4-worker", action="store_true", help="Route Whisper ASR to saved T4 Worker URL if healthy")
    parser.add_argument("--verify-with-gemini", action="store_true", help="Run grounded Gemini transcription-only cross-check")
    parser.add_argument("--commercial-safe-only", action="store_true", default=None, help="Enforce commercial_safe_only voice/model filter")
    args = parser.parse_args()

    settings = DubForgeSettings()
    settings.ensure_directories()
    video_path = Path(args.video).resolve()
    vhash = compute_video_hash(video_path)
    ckpt_dir = get_checkpoint_dir(settings, video_path, vhash)
    mgr = StageCheckpointManager(settings)

    force_s1 = args.resume_from_stage == 1
    force_s2 = args.resume_from_stage in (1, 2) or (args.resume_from_stage is None and args.stop_after_stage in (2, 4))
    force_s4 = args.resume_from_stage in (1, 2, 4) or (args.resume_from_stage is None and args.stop_after_stage in (3, 4))
    force_s3 = args.resume_from_stage in (1, 2, 3, 4, None) and args.stop_after_stage == 3

    if args.stop_after_stage == 1:
        st1 = mgr.run_stage1(video_path, ckpt_dir=ckpt_dir, force=force_s1)
        _print_stage1_summary(st1, ckpt_dir)
        return 0

    if args.stop_after_stage == 2:
        st2 = mgr.run_stage2(video_path, ckpt_dir=ckpt_dir, force=force_s2, force_stage1=force_s1)
        st1 = st2["stage1"]
        _print_stage1_summary(st1, ckpt_dir)
        _print_audit_table(st1, st2, None)
        return 0

    if args.stop_after_stage == 3:
        st3 = mgr.run_stage3(
            video_path=video_path,
            ckpt_dir=ckpt_dir,
            source_language=args.source_lang,
            target_language=args.target_lang,
            commercial_safe_only=args.commercial_safe_only,
            asr_mode=args.asr_mode,
            use_t4_worker=args.use_t4_worker,
            force=force_s3,
            force_stage4=force_s4,
            force_stage2=force_s2,
            force_stage1=force_s1,
        )
        _print_stage1_summary(st3["stage1"], ckpt_dir)
        _print_stage3_summary(st3["stage1"], st3["stage2"], st3, st3["stage4"])
        return 0

    st4 = mgr.run_stage4(
        video_path=video_path,
        ckpt_dir=ckpt_dir,
        source_language=args.source_lang,
        asr_mode=args.asr_mode,
        use_t4_worker=args.use_t4_worker,
        verify_with_gemini=args.verify_with_gemini,
        force=force_s4,
        force_stage2=force_s2,
        force_stage1=force_s1,
    )
    _print_stage1_summary(st4["stage1"], ckpt_dir)
    _print_audit_table(st4["stage1"], st4["stage2"], st4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
