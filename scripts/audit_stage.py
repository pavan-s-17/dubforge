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
from engine.core.remote_worker import RemoteWorkerClient  # noqa: E402
from engine.core.stage_checkpoints import (  # noqa: E402
    StageCheckpointManager,
    compute_video_hash,
    find_uncovered_speech_gaps,
    get_checkpoint_dir,
)
from engine.settings_store import load_settings, sanitize_worker_url, save_settings  # noqa: E402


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


def _print_stage5_summary(st5: dict[str, Any]) -> None:
    turns = st5.get("turns") or []
    tgt = str(st5.get("target_language") or "hi").upper()
    print(
        f"[STAGE 5 - {tgt}] direct_indic_to_indic={st5.get('direct_indic_to_indic')} | "
        f"register={st5.get('register')} | gemini_rejected={st5.get('gemini_rejected', False)} | "
        f"backend={st5.get('translation_backend')} | cache_hit={st5.get('cache_hit', False)}"
    )
    print("-" * 116)
    for t in turns:
        ts = float(t.get("start_s", 0.0))
        te = float(t.get("end_s", 0.0))
        em = f"{t.get('emotion', 'neutral')}({float(t.get('intensity', 0.5)):.2f})"
        rate = f"{float(t.get('aksharas_per_sec', 0.0)):.2f}ak/s {float(t.get('words_per_sec', 0.0)):.2f}w/s"
        print(
            f"S5 {t.get('turn_id', '-'):<9} | {_fmt_time(ts)} -> {_fmt_time(te)} | "
            f"{t.get('speaker_id', '-'):<10} | {em:<15} | {rate:<17} | "
            f"{t.get('source_text', '')} => {t.get('target_text', '')}"
        )
    print("-" * 116)


def _print_stage6_summary(st6: dict[str, Any]) -> None:
    clips = st6.get("clips") or []
    route = st6.get("resolved_route") or {}
    warn = st6.get("draft_cpu_fallback_warning")
    print(
        f"[STAGE 6] engine={route.get('engine')} ({route.get('label') or route.get('display_label')}) | "
        f"commercial_safe={route.get('commercial_safe')} | clips={len(clips)} | "
        f"locks_per_speaker={st6.get('voice_locks_by_speaker')}"
    )
    if warn:
        print(f"  WARNING: {warn}")
    print("-" * 116)
    for c in clips:
        print(
            f"S6 {c.get('turn_id', '-'):<9} | {c.get('speaker_id', '-'):<10} | "
            f"dur={float(c.get('clip_duration_s', 0.0)):4.2f}s | atempo={float(c.get('atempo_factor', 1.0)):4.2f}x | "
            f"lead_sil={float(c.get('leading_silence_ms', 0.0)):4.1f}ms | {c.get('voice_lock', '')}"
        )
    print("-" * 116)


def _print_stage7_summary(st7: dict[str, Any]) -> None:
    print(
        f"[STAGE 7] master={st7.get('master_mp4_path')} | "
        f"orig_lufs={st7.get('orig_lufs')} dub_lufs={st7.get('dub_lufs')} |dLUFS|={st7.get('lufs_delta')} | "
        f"orig_lra={st7.get('orig_lra')} dub_lra={st7.get('dub_lra')} dLRA={st7.get('lra_delta'):+.2f} | "
        f"song_lock_preserved={st7.get('song_lock_preserved')} (overlaps={st7.get('song_lock_overlaps')}) | "
        f"subtitle_tag_leaks={st7.get('subtitle_tag_leaks')}"
    )


def _print_stage8_summary(st8: dict[str, Any]) -> None:
    turns = st8.get("turns") or []
    f_in = int(st8.get("frames_in", 0))
    f_out = int(st8.get("frames_out", 0))
    print(
        f"[STAGE 8] status={st8.get('status')} (skip_reason={st8.get('skip_reason')}) | "
        f"eligible={st8.get('eligible_turns')} skipped={st8.get('skipped_turns')} | "
        f"device={st8.get('device') or '-'} | elapsed={float(st8.get('elapsed_sec', 0.0)):.2f}s | "
        f"frames={f_in}=={f_out} ({f_in == f_out}) | audio_stream_preserved={st8.get('audio_stream_preserved')}"
    )
    print(f"  Master : {st8.get('master_mp4_path')}")
    print("-" * 116)
    for t in turns:
        tid = str(t.get("turn_id", "-"))
        sid = str(t.get("speaker_id", "-"))
        elig = bool(t.get("eligible", False))
        rsn = str(t.get("skip_reason") or "eligible")
        cov = float(t.get("face_coverage", 0.0))
        exp_f = int(t.get("expected_frames", 0))
        print(
            f"S8 {tid:<9} | {sid:<10} | eligible={str(elig):<5} | cov={cov:4.2f} | "
            f"frames={exp_f:<4d} | reason={rsn}"
        )
    print("-" * 116)


def resolve_audit_worker_url_and_health(
    settings: DubForgeSettings,
    worker_url: str | None,
    use_t4_worker: bool,
    *,
    probe_health: bool = True,
) -> tuple[str, bool, dict[str, Any] | None]:
    """
    Sanitize & persist `--worker-url` if provided, enable `--use-t4-worker` when URL is given,
    and optionally probe live `<worker_url>/health` capabilities for Stage 6/7 audit visibility.
    """
    if worker_url is not None:
        clean_url = sanitize_worker_url(worker_url)
        if not clean_url:
            raise ValueError("--worker-url was empty after sanitization.")
        save_settings(settings, remote_worker_url=clean_url)
        eff_use = True
    else:
        rt = load_settings(settings)
        clean_url = sanitize_worker_url(rt.remote_worker_url or settings.remote_worker_url)
        eff_use = bool(use_t4_worker)

    health: dict[str, Any] | None = None
    if probe_health and eff_use and clean_url:
        try:
            health = RemoteWorkerClient(clean_url).health_check()
            print(
                f"[T4 WORKER /health] url={clean_url} | status={health.get('status')} | "
                f"cuda={health.get('cuda_available')} | gpu={health.get('gpu_name')} | "
                f"indic_f5={health.get('indic_f5_loaded')} | "
                f"indic_parler={health.get('indic_parler_loaded')} | "
                f"chatterbox={health.get('chatterbox_loaded')} | "
                f"musetalk={health.get('musetalk_loaded')} | "
                f"whisper={health.get('whisper_loaded')}"
            )
        except Exception as exc:
            print(f"[T4 WORKER /health] UNREACHABLE at {clean_url} ({exc}) — falling back locally.")
            health = None
    return clean_url, eff_use, health


def main() -> int:
    parser = argparse.ArgumentParser(description="DubForge v2.6.1 Stage-by-Stage Checkpoint Audit CLI")
    parser.add_argument("--video", required=True, help="Path to source video/audio file")
    parser.add_argument("--source-lang", default="auto", help="ISO source language code (te, hi, kn, ta, en, ja, auto)")
    parser.add_argument("--target-lang", default="hi", help="Target dubbing language code (default: hi)")
    parser.add_argument(
        "--stop-after-stage",
        type=int,
        default=4,
        choices=[1, 2, 3, 4, 5, 6, 7, 8],
        help="Stop cleanly after Stage 1, 2, 3, 4, 5, 6, 7, or 8",
    )
    parser.add_argument(
        "--resume-from-stage",
        type=int,
        default=None,
        choices=[1, 2, 3, 4, 5, 6, 7, 8],
        help="Optional stage to force re-run from (pipeline order: 1 -> 2 -> 4 -> 3 -> 5 -> 6 -> 7 -> 8)",
    )
    parser.add_argument("--asr-mode", default="whisper_large_v3", help="whisper_large_v3 | gemini_cinema | fast_small")
    parser.add_argument("--voice-engine", default="auto", help="auto | indic_f5 | dubbing_artist_bank | indic_parler | chatterbox | fast_cpu")
    parser.add_argument("--polish", action=argparse.BooleanOptionalAction, default=True, help="Enable/disable AI Studio Stage 5 polish")
    parser.add_argument("--enable-lipsync", dest="enable_lipsync", action="store_true", default=None, help="Enable Stage 8 Selective GPU Lip-Sync (MuseTalk 1.5)")
    parser.add_argument("--skip-lipsync", dest="enable_lipsync", action="store_false", help="Skip Stage 8 GPU Lip-Sync and copy Stage 7 master")
    parser.add_argument("--use-t4-worker", action="store_true", help="Route Whisper/TTS to saved T4 Worker URL if healthy")
    parser.add_argument("--worker-url", default=None, help="Kaggle/Colab T4 Worker HTTPS URL (sanitized, persisted, and activates --use-t4-worker)")
    parser.add_argument("--verify-with-gemini", action="store_true", help="Run grounded Gemini transcription-only cross-check")
    parser.add_argument("--commercial-safe-only", action="store_true", default=None, help="Enforce commercial_safe_only voice/model filter")
    args = parser.parse_args()

    settings = DubForgeSettings()
    settings.ensure_directories()
    eff_worker_url, eff_use_t4, live_worker_health = resolve_audit_worker_url_and_health(
        settings,
        args.worker_url,
        args.use_t4_worker,
        probe_health=(args.stop_after_stage in (6, 7, 8)),
    )
    video_path = Path(args.video).resolve()
    vhash = compute_video_hash(video_path)
    ckpt_dir = get_checkpoint_dir(settings, video_path, vhash)
    mgr = StageCheckpointManager(settings)

    stage_order = {1: 1, 2: 2, 4: 3, 3: 4, 5: 5, 6: 6, 7: 7, 8: 8}
    if args.resume_from_stage is not None:
        r_ord = stage_order[args.resume_from_stage]
        force_s1 = r_ord <= 1
        force_s2 = r_ord <= 2
        force_s4 = r_ord <= 3
        force_s3 = r_ord <= 4
        force_s5 = r_ord <= 5
        force_s6 = r_ord <= 6
        force_s7 = r_ord <= 7
        force_s8 = r_ord <= 8
    else:
        force_s1 = args.stop_after_stage == 1
        force_s2 = args.stop_after_stage == 2
        force_s4 = args.stop_after_stage == 4
        force_s3 = args.stop_after_stage == 3
        force_s5 = False
        force_s6 = False
        force_s7 = False
        force_s8 = args.stop_after_stage == 8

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
            use_t4_worker=eff_use_t4,
            force=force_s3,
            force_stage4=force_s4,
            force_stage2=force_s2,
            force_stage1=force_s1,
        )
        _print_stage1_summary(st3["stage1"], ckpt_dir)
        _print_stage3_summary(st3["stage1"], st3["stage2"], st3, st3["stage4"])
        return 0

    if args.stop_after_stage == 4:
        st4 = mgr.run_stage4(
            video_path=video_path,
            ckpt_dir=ckpt_dir,
            source_language=args.source_lang,
            asr_mode=args.asr_mode,
            use_t4_worker=eff_use_t4,
            verify_with_gemini=args.verify_with_gemini,
            force=force_s4,
            force_stage2=force_s2,
            force_stage1=force_s1,
        )
        _print_stage1_summary(st4["stage1"], ckpt_dir)
        _print_audit_table(st4["stage1"], st4["stage2"], st4)
        return 0

    if args.stop_after_stage == 5:
        st5 = mgr.run_stage5(
            video_path=video_path,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            polish=bool(args.polish),
            commercial_safe_only=args.commercial_safe_only,
            ckpt_dir=ckpt_dir,
            asr_mode=args.asr_mode,
            use_t4_worker=eff_use_t4,
            force=force_s5,
            force_stage3=force_s3,
            force_stage4=force_s4,
            force_stage2=force_s2,
            force_stage1=force_s1,
        )
        _print_stage1_summary(st5["stage1"], ckpt_dir)
        _print_stage5_summary(st5)
        return 0

    if args.stop_after_stage == 6:
        st6 = mgr.run_stage6(
            video_path=video_path,
            target_lang=args.target_lang,
            source_lang=args.source_lang,
            voice_engine=args.voice_engine,
            polish=bool(args.polish),
            commercial_safe_only=args.commercial_safe_only,
            use_t4_worker=eff_use_t4,
            remote_worker_url=eff_worker_url or None,
            worker_health=live_worker_health,
            ckpt_dir=ckpt_dir,
            asr_mode=args.asr_mode,
            force=force_s6,
            force_stage5=force_s5,
            force_stage3=force_s3,
            force_stage4=force_s4,
            force_stage2=force_s2,
            force_stage1=force_s1,
        )
        _print_stage1_summary(st6["stage1"], ckpt_dir)
        _print_stage5_summary(st6["stage5"])
        _print_stage6_summary(st6)
        return 0

    if args.stop_after_stage == 7:
        st7 = mgr.run_stage7(
            video_path=video_path,
            target_lang=args.target_lang,
            source_lang=args.source_lang,
            voice_engine=args.voice_engine,
            polish=bool(args.polish),
            commercial_safe_only=args.commercial_safe_only,
            use_t4_worker=eff_use_t4,
            remote_worker_url=eff_worker_url or None,
            worker_health=live_worker_health,
            ckpt_dir=ckpt_dir,
            asr_mode=args.asr_mode,
            force=force_s7,
            force_stage6=force_s6,
            force_stage5=force_s5,
            force_stage3=force_s3,
            force_stage4=force_s4,
            force_stage2=force_s2,
            force_stage1=force_s1,
        )
        _print_stage1_summary(st7["stage1"], ckpt_dir)
        _print_stage5_summary(st7["stage5"])
        _print_stage6_summary(st7["stage6"])
        _print_stage7_summary(st7)
        return 0

    eff_enable_ls = True if args.enable_lipsync is None else bool(args.enable_lipsync)
    st8 = mgr.run_stage8(
        video_path=video_path,
        target_lang=args.target_lang,
        source_lang=args.source_lang,
        voice_engine=args.voice_engine,
        polish=bool(args.polish),
        commercial_safe_only=args.commercial_safe_only,
        use_t4_worker=eff_use_t4,
        enable_lipsync=eff_enable_ls,
        remote_worker_url=eff_worker_url or None,
        worker_health=live_worker_health,
        ckpt_dir=ckpt_dir,
        asr_mode=args.asr_mode,
        force=force_s8,
        force_stage7=force_s7,
        force_stage6=force_s6,
        force_stage5=force_s5,
        force_stage3=force_s3,
        force_stage4=force_s4,
        force_stage2=force_s2,
        force_stage1=force_s1,
    )
    _print_stage1_summary(st8["stage1"], ckpt_dir)
    _print_stage5_summary(st8["stage5"])
    _print_stage6_summary(st8["stage6"])
    _print_stage7_summary(st8["stage7"])
    _print_stage8_summary(st8)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
