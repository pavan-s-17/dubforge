# DubForge Cinema Dubbing Studio — Design System (`Obsidian Fairlight Workstation`)

> **Stitch Project ID:** `projects/15766056916135515134`  
> **Stitch Screen ID:** `projects/15766056916135515134/screens/78bb8c1ec7944cc5a83ec6c0948cabcf`  
> **Stitch Design System Asset:** `assets/02eafb84ddcf414b92fada2768322718`

---

## 1. Visual Theme & Atmosphere

Inspired by **DaVinci Resolve Fairlight** darkroom audio post-production suites, DubForge uses a **high-density obsidian workstation aesthetic** calibrated for multi-hour mastering sessions with zero visual clutter:

- **Surface Philosophy:** Ultra-low-reflectance obsidian and slate tonal steps instead of heavy shadows or glossy gradients.
- **Structural Rhythm:** Panes, track lanes, and cue sheet rows are divided by crisp **`1px` hairline borders** (`#242933`) with tight `8px` (`0.5rem`) pane gutters and `12px` (`0.75rem`) outer margins.
- **Signal Legibility:** Stem categories are immediately scannable by color role—luminous **cyan/emerald** for replaceable dialogue and live transport, **warm amber/gold** for locked singing/music stems, and **muted violet** for locked action/Foley SFX tracks.

---

## 2. Color Palette & Semantic Stem Roles

| Role | Token | Hex | Usage |
| :--- | :--- | :--- | :--- |
| **Deep Obsidian Canvas** | `--color-background` | `#0B0D10` | App shell, recessed waveform wells, video matte, input fills |
| **Workstation Panel** | `--color-card` | `#13171E` | Primary dock panels (Preview, Chunk Queue, Timeline, Script Editor) |
| **Elevated Control Surface** | `--color-secondary` | `#181C24` | Top console header bars, active tabs, drawers, modals, hover rows |
| **Raised Interactive Surface** | `--color-surface-high` | `#272A30` | Active switcher buttons, track controls |
| **1px Hairline Border** | `--color-border` | `#242933` | Pane dividers, table rules, button outlines, meter housings |
| **Subtle Variant Outline** | `--color-outline-variant` | `#3D494C` | Active focus frames and subtle contrast edges |
| **Primary Studio Text** | `--color-foreground` | `#E1E2EB` | High-contrast labels, dialogue text, active timecodes |
| **Muted Telemetry Text** | `--color-muted-foreground` | `#94A3B8` | Metadata, secondary headings, column headers, inactive labels |
| **Dialogue & Transport Cyan** | `--color-primary` | `#06B6D4` | Start/Process CTAs, playhead needle, active chunk highlight |
| **Luminous Cyan Highlight** | `--color-primary-bright` | `#4CD7F6` | Timecode readout, active nav border, cyan status text |
| **Active Speech Emerald** | `--color-emerald-signal` | `#10B981` | Active dubbed dialogue peaks, Gate-1 bypass, 4K `-c:v copy` lock |
| **Bright Emerald Telemetry** | `--color-emerald-bright` | `#4EDEA3` | Healthy status LEDs (`Sidecar Online`, `Completed`, `<1.15x` syllable fit) |
| **Locked Songs / BGM Amber** | `--color-amber-lock` | `#F59E0B` | Singing lock badges, music stem waveform envelope, warning indicators |
| **Amber Text Highlight** | `--color-amber-bright` | `#FFB95F` | `SINGING LOCK` badge text, locked music cue labels |
| **Locked Fight / Foley SFX Violet** | `--color-violet-sfx` | `#8B5CF6` | Action/Foley SFX waveform lane, transient lock markers |
| **Violet SFX Text** | `--color-violet-bright` | `#A78BFA` | `SFX LOCK` badge text and track header accent |
| **Destructive / Mute Rose** | `--color-destructive` | `#EF4444` | Muted track state, failed job alert, clip red meter cap |

---

## 3. Typography Rules

DubForge pairs **Inter** (sans-serif precision labels & script text) with **JetBrains Mono** (strictly `font-variant-numeric: tabular-nums` for non-jittering timecodes, LUFS/dB meters, syllable budgets, and frequency readouts). Both include clean offline system fallbacks for local Windows/Tauri operation.

| Scale Role | Font | Size / Line Height | Weight | Tracking | Usage |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `headline-md` | Inter | `18px / 24px` | `600` | `-0.015em` | Settings drawer & dialog titles |
| `headline-sm` | Inter | `14px / 20px` | `600` | `-0.01em` | Studio header wordmark (`DubForge Studio`), pane headers |
| `body-md` | Inter | `13px / 18px` | `400` | `0` | Source transcription & editable dubbed script lines |
| `body-sm` | Inter | `12px / 16px` | `400` | `0` | Compact control labels, banners, secondary copy |
| `label-lg` | Inter | `11px / 14px` | `600` | `0.04em` | Uppercase track headers, column titles, compact buttons |
| `label-sm` | Inter | `10px / 12px` | `500` | `0.05em` | Micro status badges (`DUB ACTIVE`, `SINGING LOCK`, `SFX LOCK`) |
| `timecode-lg` | JetBrains Mono | `20px / 24px` | `600` | `0.02em` | Master preview HUD playhead counter (`tabular-nums`) |
| `metric-md` | JetBrains Mono | `12px / 16px` | `500` | `0` | Cue sheet timecode spans, file paths, LUFS values |
| `metric-sm` | JetBrains Mono | `10px / 14px` | `500` | `0` | Syllable budget chips (`14/15 syl`), Hz/dB speaker bank metrics |

---

## 4. Component Stylings

### Top Transport & Job Console Bar
- Sticky full-width dark console (`#13171E` panel + `#181C24` elevated sub-row) bordered below by `1px solid #242933`.
- Left cluster: `DubForge Studio` wordmark with cyan acoustic wave badge, emerald live health LED (`Sidecar Online (WAL)` / `Demo Preview Mode`), and optional **AI Studio** active pill when Gemini dialogue polish is enabled.
- Job row: recessed `#0B0D10` file path input (`1px solid #242933`), `Browse` file trigger, compact Source -> Target language selector pair (`Auto -> Hindi / Kannada / Telugu / Tamil / Spanish`), `Fast CPU` vs `Voice Clone` segmented control, Lip-Sync quality selector (`Off (-c:v copy)`, `Draft 256`, `Master 512`, `T4 Worker`), Settings gear button (`AI Studio & T4 Worker`), `Resume Job` recovery button (when paused), and solid cyan `#06B6D4` (`text-[#0B0D10]`) **Process Video** primary action button.

### Upper Split Monitoring Stage (7 / 5 Grid)
- **Left (`lg:col-span-7`):** `#13171E` Video Preview workstation pane with `1px solid #242933` border, clickable **Chunk Selector strip** across the top header bar, `4K Pass-Through` emerald badge, **Download Master** button when completed, crisp matte `#0B0D10` 16:9 `<video>` frame with tabular monospace timecode overlay and live Gate lock badge, plus a compact `#181C24` transport bar (Play/Pause, tabular timecode, interactive cyan scrub bar).
- **Right (`lg:col-span-5`):**
  - **Scene-Aware Chunk Progress Queue:** `#13171E` card displaying live stage status text, overall percentage progress bar (`#06B6D4` fill over `#0B0D10` track), and clickable per-chunk tiles showing checkpoint badge, clean-speech Gate-1 bypass or 3-stem separation status, dialogue percentage, locked singing duration, and synced frame ratios.
  - **Global Speaker Bank:** Paired bottom section rendering detected voices as high-density speaker pills (`SPEAKER_XX`, pitch `Hz`, reference SNR `dB`, and speaking duration) anchored on `#0B0D10` recessed cards.

### Interactive Multi-Track Waveform Timeline
- Full-width `#13171E` Fairlight-style mixer panel with interactive timecode ruler (`tabular-nums`) and `1px` glowing cyan playhead needle (`#4CD7F6`).
- Synchronized stem lanes with fixed left track header (`184px` / `w-44`–`w-48`), **Solo (`S`)** & **Mute (`M`)** micro-toggles (`20px × 20px`), stem padlock indicator on locked stems, and recessed `#0B0D10` waveform envelope lanes:
  1. **Original Mix** (Slate `#64748B` envelope)
  2. **A1 • Dialogue (Dubbed)** (Emerald/Cyan `#10B981` / `#06B6D4` peaks, replaceable)
  3. **A2 • Songs / BGM** (Warm Amber `#F59E0B` peaks + Amber Padlock)
  4. **A3 • Action & Foley SFX** (Muted Violet `#8B5CF6` spikes + Violet Padlock)

### Segment Script & Cue Sheet Editor
- Scrolling dense matrix (`#13171E` container, `#0B0D10` row wells) listing speaker chip, tabular start -> end timecode span, acoustic gate status (`DUB ACTIVE`, `SINGING LOCK`, `SFX LOCK`), original ASR source line, editable target dialogue box, live **Syllable Budget Meter** (`atempo`, target syllables, fit badge), and fast **`<3s` Regenerate** button (`Synthesizing...` active feedback).

### AI Studio & T4 Worker Settings Drawer / Modal
- `#13171E` elevated dialog over dimmed `#0B0D10/80` backdrop containing:
  1. **Optional Free Google AI Studio Script Polisher** toggle (`OFF` by default -> 100% offline local `IndicTrans2` CT2), masked **Gemini API Key** field stored strictly locally in `workspace/settings.json` (never committed), model selector (`gemini-3.8-flash` default / `gemini-4-hydrogen` / `gemini-3.5-flash-lite`), and **Test API Key** live check button.
  2. **Optional Free Kaggle / Colab T4 GPU Worker URL** input (`https://xxxx.trycloudflare.com`) and **Test Worker** live health check button (proxied cleanly via local FastAPI sidecar).

---

## 5. Layout & Spacing Tokens (`src/index.css`)

- **Radius:** Sharp hardware-console radii (`4px` controls, `6px` cards/inputs, `2px` micro-badges; `9999px` only for status LEDs and A/B pills).
- **Elevation:** Flat obsidian tonal stepping (`#0B0D10` -> `#13171E` -> `#181C24`) paired with `1px solid #242933` borders and restrained active glows (`0 0 8px rgba(6, 182, 212, 0.25)`).
- **Scrollbar:** Custom darkroom `6px` track (`#0B0D10`) and `#242933` thumb (`#3D494C` on hover).
