"use client";

import { useEffect, useRef, useCallback, useState, useMemo } from "react";
import {
  useDetectSynthStream,
  type DetectSynthResponse,
  type TimelineEvent,
} from "./hooks/useDetectSynthStream";

// Backend HTTP base. Sourced from NEXT_PUBLIC_API_URL at build time so the same
// bundle targets localhost in dev and a real host in prod. Falls back to the
// local dev default when unset. Mirrors NEXT_PUBLIC_WS_URL in the stream hook.
const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

// ═══════════════════════════════════════════════════════════════
// Helper: Verdict → Color mapping
// ═══════════════════════════════════════════════════════════════

function getVerdictColor(verdict: string): string {
  switch (verdict) {
    case "GENUINE":
      return "#10b981";
    // D7.19 — "not enough evidence yet" is neither safe nor an accusation.
    // It gets its own neutral slate, never the green that GENUINE owns.
    case "INSUFFICIENT_EVIDENCE":
      return "#94a3b8";
    case "SUSPICIOUS":
      return "#f59e0b";
    case "SYNTHETIC":
      return "#ef4444";
    case "EMERGENCY":
      return "#dc2626";
    default:
      return "#64748b";
  }
}

function getVerdictClass(verdict: string): string {
  switch (verdict) {
    case "GENUINE":
      return "genuine";
    case "INSUFFICIENT_EVIDENCE":
      return "pending";
    case "SUSPICIOUS":
      return "suspicious";
    case "SYNTHETIC":
      return "synthetic";
    case "EMERGENCY":
      return "emergency";
    default:
      return "genuine";
  }
}

// Geometric severity markers, not emoji. Emoji render differently on every
// platform, carry a cartoon register a security console should not have, and
// here they were purely redundant — the badge is already colour-coded and
// labelled. These read as instrumentation and degrade gracefully in mono.
function getVerdictIcon(verdict: string): string {
  switch (verdict) {
    case "GENUINE":
      return "●";
    case "INSUFFICIENT_EVIDENCE":
      return "◌";
    case "SUSPICIOUS":
      return "▲";
    case "SYNTHETIC":
      return "◆";
    case "EMERGENCY":
      return "■";
    default:
      return "○";
  }
}

// The wire verdict is an enum; the screen needs prose. Only this one differs.
function getVerdictLabel(verdict: string): string {
  return verdict === "INSUFFICIENT_EVIDENCE" ? "NOT ENOUGH SPEECH" : verdict;
}

// ═══════════════════════════════════════════════════════════════
// Gauge Component
// ═══════════════════════════════════════════════════════════════

function ThreatGauge({
  score,
  verdict,
  speechChunks,
  minRequired,
  committed,
  pendingTier,
  escProgress,
  escRequired,
  peakScore,
  strongFraction,
  provisional,
  source,
}: {
  score: number;
  verdict: string;
  speechChunks: number;
  minRequired: number;
  committed: boolean;
  pendingTier: string;
  escProgress: number;
  escRequired: number;
  peakScore: number;
  strongFraction: number;
  provisional: number;
  // D8.6 — the capture row and the evidence label give ADVICE, and advice for
  // a live microphone is wrong for a finished file. A clip cannot "move
  // closer", and a file that has already been read in full is not "gathering"
  // anything. Same numbers, different sentence.
  source: "live" | "file" | "idle";
}) {
  const radius = 80;
  const strokeWidth = 12;
  const circumference = Math.PI * radius; // Semi-circle
  // D7.16 — never render a hard 0.00 while the window is still filling.
  // window_max_mean is 0.0 until it holds CALL_WINDOW_CHUNKS speech chunks,
  // and a meter reading 0.00 asserts "no threat" when the truth is "not
  // measured yet". Show the cumulative mean, dimmed and labelled, until the
  // real statistic exists.
  const shown = committed ? score : provisional;
  const clamped = Math.max(0, Math.min(1, shown));
  const offset = circumference - clamped * circumference;
  const color = committed ? getVerdictColor(verdict) : "var(--text-dim)";
  const pct = Math.min(100, (speechChunks / Math.max(1, minRequired)) * 100);

  return (
    <div className="gauge-container">
      <svg className="gauge-svg" viewBox="0 0 200 120">
        {/* Track */}
        <path
          className="gauge-track"
          d="M 20 100 A 80 80 0 0 1 180 100"
          strokeWidth={strokeWidth}
          fill="none"
        />
        {/* Fill */}
        <path
          className="gauge-fill"
          d="M 20 100 A 80 80 0 0 1 180 100"
          strokeWidth={strokeWidth}
          fill="none"
          stroke={color}
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          strokeLinecap="round"
        />
        {/* Score text */}
        <text className="gauge-score" x="100" y="90">
          {clamped.toFixed(2)}
        </text>
        <text className="gauge-label" x="100" y="115">
          {committed ? "Call Score" : "Provisional"}
        </text>
      </svg>
      <div className={`verdict-badge verdict-badge--${getVerdictClass(verdict)}`}>
        {getVerdictIcon(verdict)} {getVerdictLabel(verdict)}
      </div>

      {/* D7.12 — make the evidence hold VISIBLE.
          Until `minRequired` speech chunks have accumulated, the verdict is
          deliberately held at GENUINE no matter how high the score goes (D7.9,
          the guard that stopped real callers being accused). With nothing on
          screen saying so, a correctly-detected spoof reading GENUINE looks
          like a broken detector — which is exactly how it looked during
          testing, one chunk short of committing. */}
      {/* D7.15 — capture quality, so a weak take is diagnosable in the first
          few seconds instead of after 40 s. Measured on the same Sarvam clip:
          a run with peak 0.82 / 40% strong flagged; a run with peak 0.67 / 5%
          strong carried LESS evidence than real human speech and could not.
          Reported only — it never touches the verdict. */}
      {/* D8.7 — THIS ROW MEANS TWO DIFFERENT THINGS, so it says two different
          things. On a live mic it is CAPTURE QUALITY (D7.15): a low peak means
          the microphone is not picking up enough to judge, and "move closer"
          is actionable. On a FILE nothing can be re-captured, and the same two
          numbers describe the SCORE DISTRIBUTION instead.

          Read as capture advice, they inverted the result. A real human
          correctly cleared showed peak 0.45 / strong 0% and the console said
          "very weak signal in this clip" — but 0% of chunks above 0.5 is
          precisely what genuine speech should look like. It is corroborating
          evidence, rendered as doubt.

          The colour was inverted too: peak >= 0.7 painted GREEN because a hot
          microphone is good, so the more incriminating a file was, the safer
          it looked. Files get neutral colour and no advice — the numbers are
          still worth showing, the mic coaching is not. */}
      <div className="capture">
        <span className="capture__k">
          {source === "file" ? "chunk scores" : "capture"}
        </span>
        <span
          className="capture__v"
          style={{
            color:
              source === "file"
                ? "var(--text-secondary)"
                : peakScore >= 0.7
                ? "var(--threat-genuine)"
                : peakScore >= 0.5
                ? "var(--threat-suspicious)"
                : "var(--text-dim)",
          }}
        >
          peak {peakScore.toFixed(2)}
        </span>
        <span className="capture__v">
          {(strongFraction * 100).toFixed(0)}% above 0.5
        </span>
        {source !== "file" && (
          <span className="capture__hint">
            {peakScore >= 0.7
              ? "good"
              : peakScore >= 0.5
              ? "weak — move source closer"
              : "very weak — raise volume"}
          </span>
        )}
      </div>

      <div className="evidence">
        <div className="evidence__bar">
          <div
            className="evidence__fill"
            style={{ width: `${pct}%`, background: committed ? color : "var(--text-dim)" }}
          />
        </div>
        <div className="evidence__label">
          {!committed
            ? source === "file"
              ? `clip too short · ${speechChunks}/${minRequired} speech chunks — verdict withheld`
              : `gathering evidence · ${speechChunks}/${minRequired} speech chunks`
            : /* D7.14 — the second hold, made visible. Reaching the chunk
                 minimum only makes a verdict ELIGIBLE; the tier must then hold
                 for escRequired chunks. A call measured at 0.4202 stopped 2
                 chunks into that window and displayed GENUINE, with nothing on
                 screen to say a countdown was even running. */
              pendingTier !== "GENUINE" && pendingTier !== verdict
              ? `confirming ${pendingTier} · ${escProgress}/${escRequired}${
                  source === "file" ? "" : " — keep going"
                }`
              : `verdict committed · ${speechChunks} speech chunks`}
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════
// Waveform Component
// ═══════════════════════════════════════════════════════════════

function WaveformVisualizer({
  analyserRef,
  isActive,
  verdictColor,
}: {
  analyserRef: React.RefObject<AnalyserNode | null>;
  isActive: boolean;
  verdictColor: string;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animRef = useRef<number>(0);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const analyser = analyserRef.current;
    if (!canvas || !analyser) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const width = canvas.width;
    const height = canvas.height;

    const bufferLength = analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);
    analyser.getByteTimeDomainData(dataArray);

    ctx.clearRect(0, 0, width, height);

    // Grid lines
    ctx.strokeStyle = "rgba(148, 163, 184, 0.05)";
    ctx.lineWidth = 1;
    for (let y = 0; y < height; y += 20) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    // Center line
    ctx.strokeStyle = "rgba(148, 163, 184, 0.1)";
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
    ctx.stroke();

    // Waveform
    ctx.lineWidth = 2;
    ctx.strokeStyle = verdictColor;
    ctx.shadowColor = verdictColor;
    ctx.shadowBlur = 8;
    ctx.beginPath();

    const sliceWidth = width / bufferLength;
    let x = 0;

    for (let i = 0; i < bufferLength; i++) {
      const v = dataArray[i] / 128.0;
      const y = (v * height) / 2;
      if (i === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
      x += sliceWidth;
    }

    ctx.stroke();
    ctx.shadowBlur = 0;

    // Self-referencing rAF loop, same as monitorAudioLevel in
    // useDetectSynthStream.ts — the reference resolves on a later frame.
    // eslint-disable-next-line react-hooks/immutability
    animRef.current = requestAnimationFrame(draw);
  }, [analyserRef, verdictColor]);

  useEffect(() => {
    if (isActive) {
      draw();
    }
    return () => cancelAnimationFrame(animRef.current);
  }, [isActive, draw]);

  // Resize canvas to container
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const resize = () => {
      const rect = canvas.parentElement?.getBoundingClientRect();
      if (rect) {
        canvas.width = rect.width;
        canvas.height = rect.height;
      }
    };
    resize();
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, []);

  return (
    <div className="waveform-container">
      <canvas ref={canvasRef} className="waveform-canvas" />
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════
// Metric Card
// ═══════════════════════════════════════════════════════════════

function MetricCard({
  label,
  value,
  colorClass,
}: {
  label: string;
  value: string;
  colorClass?: string;
}) {
  return (
    <div className="metric-card">
      <div className="metric-card__label">{label}</div>
      <div className={`metric-card__value ${colorClass || ""}`}>{value}</div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════
// Timeline Event Row
// ═══════════════════════════════════════════════════════════════

// D7.24 — the timeline logs one row per speech chunk and labels it with the
// CALL verdict at that instant. Once INSUFFICIENT_EVIDENCE became a real
// verdict (D7.19), a 58-chunk session printed it 43 times before committing —
// technically true, unreadable in practice, and it made a working detection
// look like a stuck error. The gathering phase gets one short neutral word
// instead. The information is not lost: the row where "LISTENING" turns into
// a verdict is exactly the chunk the engine committed on.
function timelineLabel(verdict: string): string {
  return verdict === "INSUFFICIENT_EVIDENCE" ? "LISTENING" : verdict;
}

function TimelineEventRow({ event }: { event: TimelineEvent }) {
  const color = getVerdictColor(event.verdict);
  const time = event.timestamp.toLocaleTimeString("en-IN", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });

  return (
    <div className="timeline-event">
      <div className="timeline-event__dot" style={{ background: color }} />
      <div className="timeline-event__text">
        {event.isSpeech
          ? `${timelineLabel(event.verdict)} (${event.score.toFixed(3)})`
          : "Silence — skipped"}
      </div>
      <div className="timeline-event__time">{time}</div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════
// Grad-CAM Panel
// ═══════════════════════════════════════════════════════════════

// The uploaded file's waveform, with the flagged moments marked on it.
//
// D7.22 — "show exactly at what point it was flagged" needs a time axis to
// point AT. The Grad-CAM grids say which time-frequency cells mattered inside
// a 500 ms chunk; this says where those chunks sit in the recording. Without
// it the console had a live-only waveform card that read "Microphone
// Inactive" while a fully analysed 43-chunk file sat directly beneath it.
//
// Peaks are computed in the browser from the same file that was uploaded, so
// nothing extra crosses the wire.
function FileWaveform({
  file,
  peaks,
  durationMs,
  regions,
  color,
}: {
  file: File | null;
  peaks: number[];
  durationMs: number;
  regions: GradCamRegion[];
  color: string;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const rafRef = useRef<number | null>(null);
  // The end of the current clip, in seconds. Set when a flagged band is
  // clicked so playback stops at the end of THAT chunk; null = play on.
  const stopAtRef = useRef<number | null>(null);

  const [url, setUrl] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const [posMs, setPosMs] = useState(0);
  const [activeRegion, setActiveRegion] = useState<number | null>(null);
  // Ground truth for the time axis. audio_duration_ms is computed server-side
  // from the resampled sample count; the element knows the real thing. Using
  // the element keeps the highlights aligned with what you actually hear even
  // if the two ever disagree.
  const [realMs, setRealMs] = useState<number | null>(null);
  const totalMs = realMs ?? durationMs;

  // One object URL per file, revoked on replace — otherwise every upload
  // leaks a blob for the lifetime of the tab.
  useEffect(() => {
    if (!file) return;
    const u = URL.createObjectURL(file);
    // The canonical object-URL pattern: create from `file`, revoke on
    // cleanup/change. A useMemo has no cleanup hook, so it would leak the
    // previous blob URL on every file change instead of revoking it.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [file]);

  // Stop cleanly whenever the file changes or the card unmounts, so audio can
  // never keep playing under a different analysis.
  useEffect(() => {
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      audioRef.current?.pause();
    };
  }, [url]);

  const tick = useCallback(() => {
    const a = audioRef.current;
    if (!a) return;
    setPosMs(a.currentTime * 1000);
    const stopAt = stopAtRef.current;
    if (stopAt !== null && a.currentTime >= stopAt) {
      a.pause();
      setPlaying(false);
      setActiveRegion(null);
      stopAtRef.current = null;
      return;
    }
    // Self-referencing rAF loop, same justification as draw() above.
    // eslint-disable-next-line react-hooks/immutability
    rafRef.current = requestAnimationFrame(tick);
  }, []);

  const playFrom = useCallback(
    (startMs: number, endMs: number | null, regionIdx: number | null) => {
      const a = audioRef.current;
      if (!a) return;
      stopAtRef.current = endMs === null ? null : endMs / 1000;
      setActiveRegion(regionIdx);
      a.currentTime = startMs / 1000;
      void a.play().then(() => {
        setPlaying(true);
        if (rafRef.current) cancelAnimationFrame(rafRef.current);
        rafRef.current = requestAnimationFrame(tick);
      });
    },
    [tick]
  );

  const toggle = useCallback(() => {
    const a = audioRef.current;
    if (!a) return;
    if (playing) {
      a.pause();
      setPlaying(false);
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    } else {
      stopAtRef.current = null;
      setActiveRegion(null);
      void a.play().then(() => {
        setPlaying(true);
        rafRef.current = requestAnimationFrame(tick);
      });
    }
  }, [playing, tick]);

  // Click the trace to seek; click inside a flagged band to hear just that
  // chunk. Which one you hit is decided by the time under the cursor, so the
  // bands are exactly as clickable as they look.
  const onCanvasClick = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>) => {
      const rect = e.currentTarget.getBoundingClientRect();
      const t = ((e.clientX - rect.left) / rect.width) * totalMs;
      const hit = regions.findIndex(
        (r) => t >= r.t_start_ms && t <= r.t_end_ms
      );
      if (hit >= 0) {
        playFrom(regions[hit].t_start_ms, regions[hit].t_end_ms, hit);
      } else {
        playFrom(t, null, null);
      }
    },
    [regions, totalMs, playFrom]
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || peaks.length === 0) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    regions.forEach((r, i) => {
      const x0 = (r.t_start_ms / totalMs) * w;
      const x1 = (r.t_end_ms / totalMs) * w;
      const active = i === activeRegion;
      ctx.fillStyle = active
        ? "rgba(251, 191, 36, 0.42)"
        : "rgba(251, 191, 36, 0.22)";
      ctx.fillRect(x0, 0, Math.max(x1 - x0, 2), h);
      ctx.fillStyle = "rgba(251, 191, 36, 0.9)";
      ctx.fillRect(x0, 0, Math.max(x1 - x0, 2), active ? 3 : 2);
    });

    ctx.strokeStyle = "rgba(148,163,184,0.15)";
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    ctx.fillStyle = color;
    const bw = w / peaks.length;
    for (let i = 0; i < peaks.length; i++) {
      const amp = Math.max(peaks[i] * (h / 2), 0.5);
      ctx.fillRect(i * bw, h / 2 - amp, Math.max(bw - 0.5, 0.5), amp * 2);
    }
  }, [peaks, totalMs, regions, color, activeRegion]);

  const pct = totalMs > 0 ? Math.min(posMs / totalMs, 1) * 100 : 0;
  const fmt = (ms: number) =>
    `${Math.floor(ms / 60000)}:${String(Math.floor((ms % 60000) / 1000)).padStart(2, "0")}`;

  return (
    <div>
      {url && (
        <audio
          ref={audioRef}
          src={url}
          preload="metadata"
          onLoadedMetadata={(e) => {
            const d = e.currentTarget.duration;
            if (Number.isFinite(d) && d > 0) setRealMs(d * 1000);
          }}
          onEnded={() => {
            setPlaying(false);
            setActiveRegion(null);
          }}
        />
      )}

      <div style={{ position: "relative" }}>
        <canvas
          ref={canvasRef}
          onClick={onCanvasClick}
          style={{
            width: "100%",
            height: 120,
            display: "block",
            cursor: "pointer",
          }}
        />
        {/* Playhead as a positioned element, not a canvas redraw — the trace
            is static, so repainting it 60x a second would be waste. */}
        {playing && (
          <div
            style={{
              position: "absolute",
              top: 0,
              bottom: 0,
              left: `${pct}%`,
              width: 1,
              background: "var(--text)",
              opacity: 0.8,
              pointerEvents: "none",
            }}
          />
        )}
      </div>

      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: "var(--space-md)",
          fontSize: 10,
          color: "var(--text-dim)",
          marginTop: 6,
          fontVariantNumeric: "tabular-nums",
        }}
      >
        <button
          onClick={toggle}
          disabled={!url}
          style={{
            background: "var(--bg-elevated)",
            border: "1px solid rgba(148,163,184,0.18)",
            borderRadius: "var(--radius-sm)",
            color: "var(--text)",
            padding: "3px 10px",
            fontSize: 11,
            cursor: url ? "pointer" : "default",
            fontFamily: "var(--font-mono)",
          }}
        >
          {playing ? "❚❚" : "▶"}
        </button>
        <span>
          {fmt(posMs)} / {fmt(totalMs)}
        </span>
        <span style={{ flex: 1, textAlign: "right", opacity: 0.7 }}>
          {regions.length > 0
            ? `click the trace to seek · click a flagged band to hear that ${(
                (regions[0].t_end_ms - regions[0].t_start_ms) / 1000
              ).toFixed(1)}s moment`
            : "click the trace to seek"}
        </span>
      </div>
    </div>
  );
}

// Downsample decoded audio to a drawable envelope.
async function computePeaks(file: File, buckets = 600): Promise<number[] | null> {
  try {
    const AC =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext })
        .webkitAudioContext;
    const ctx = new AC();
    const buf = await ctx.decodeAudioData(await file.arrayBuffer());
    const data = buf.getChannelData(0);
    const step = Math.max(1, Math.floor(data.length / buckets));
    const peaks: number[] = [];
    for (let i = 0; i < buckets; i++) {
      let peak = 0;
      const start = i * step;
      for (let j = start; j < start + step && j < data.length; j++) {
        const v = Math.abs(data[j]);
        if (v > peak) peak = v;
      }
      peaks.push(peak);
    }
    void ctx.close();
    return peaks;
  } catch {
    // A browser that cannot decode this codec still gets the full analysis —
    // only the picture is missing, so this degrades rather than fails.
    return null;
  }
}

type GradCamRegion = {
  chunk_index: number;
  t_start_ms: number;
  t_end_ms: number;
  score: number;
  grid: number[][];
  grid_rows: number;
  grid_cols: number;
  nyquist_hz: number;
};

// A SEQUENTIAL ramp: one hue, dark -> bright, monotonic in lightness
// (0.27 / 0.39 / 0.54 / 0.70 / 0.84). The old render used the JET colormap,
// which is a rainbow — the documented anti-pattern for magnitude, because hue
// order carries no intrinsic sense of "more" and the yellow-cyan bands invent
// edges the data does not have.
const CAM_RAMP = ["#1e2536", "#5c3d12", "#9a6410", "#d18f0c", "#fbbf24"];

function camStep(v: number): string {
  if (v < 0.05) return CAM_RAMP[0];
  if (v < 0.25) return CAM_RAMP[1];
  if (v < 0.5) return CAM_RAMP[2];
  if (v < 0.75) return CAM_RAMP[3];
  return CAM_RAMP[4];
}

// The evidence map, drawn as the cells it actually is.
//
// D7.20 — this replaces a bilinear-upscaled PNG. The model emits a 32x15 map,
// 480 numbers; the PNG stretched them across ~3.8 million pixels, so the
// screen showed smooth organic blobs implying a resolution the model does not
// have. Discrete cells show the evidence AND its true precision at once.
function GradCamGrid({ region }: { region: GradCamRegion }) {
  const { grid, grid_rows, grid_cols, nyquist_hz } = region;
  const durMs = region.t_end_ms - region.t_start_ms;

  return (
    <div style={{ marginBottom: "var(--space-md)" }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "baseline",
          fontSize: 11,
          color: "var(--text-dim)",
          marginBottom: 6,
          fontVariantNumeric: "tabular-nums",
        }}
      >
        <span>
          {(region.t_start_ms / 1000).toFixed(2)}s – {(region.t_end_ms / 1000).toFixed(2)}s
          <span style={{ opacity: 0.5 }}> · chunk {region.chunk_index}</span>
        </span>
        <span style={{ color: "var(--threat-suspicious)" }}>{region.score.toFixed(3)}</span>
      </div>

      <div style={{ display: "flex", gap: 6 }}>
        {/* frequency axis — high at top, the way a spectrogram is read */}
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            justifyContent: "space-between",
            fontSize: 9,
            color: "var(--text-dim)",
            opacity: 0.6,
            textAlign: "right",
            minWidth: 26,
            paddingBottom: 12,
          }}
        >
          <span>{(nyquist_hz / 1000).toFixed(0)}k</span>
          <span>Hz</span>
          <span>0</span>
        </div>

        <div style={{ width: "fit-content" }}>
          <div
            style={{
              display: "grid",
              // Explicit cell size, not 1fr. Stretching 15 columns across the
              // card width gave 26px-wide by 5px-tall slivers — the same
              // distortion as the upscaled PNG, just rectangular. Fixed cells
              // keep the map's aspect honest and the block compact.
              gridTemplateColumns: `repeat(${grid_cols}, 12px)`,
              gridTemplateRows: `repeat(${grid_rows}, 6px)`,
              gap: 1,
              width: "fit-content",
            }}
          >
            {grid.flatMap((row, r) =>
              row.map((v, c) => (
                <div
                  key={`${r}-${c}`}
                  title={`${v.toFixed(2)} importance · ${(
                    ((grid_rows - r) / grid_rows) * (nyquist_hz / 1000)
                  ).toFixed(1)} kHz · +${((c / grid_cols) * durMs).toFixed(0)} ms`}
                  style={{ background: camStep(v), borderRadius: 1 }}
                />
              ))
            )}
          </div>
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              fontSize: 9,
              color: "var(--text-dim)",
              opacity: 0.6,
              marginTop: 3,
            }}
          >
            <span>0 ms</span>
            <span>{durMs.toFixed(0)} ms</span>
          </div>
        </div>
      </div>
    </div>
  );
}

function CamLegend({ rows, cols }: { rows: number; cols: number }) {
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        fontSize: 10,
        color: "var(--text-dim)",
        marginTop: 2,
      }}
    >
      <span style={{ opacity: 0.65 }}>
        {rows}×{cols} cells — the model&apos;s true resolution
      </span>
      <span style={{ display: "flex", alignItems: "center", gap: 4 }}>
        <span style={{ opacity: 0.65 }}>less</span>
        {CAM_RAMP.map((c) => (
          <span
            key={c}
            style={{ width: 10, height: 10, background: c, borderRadius: 1, display: "block" }}
          />
        ))}
        <span style={{ opacity: 0.65 }}>more</span>
      </span>
    </div>
  );
}

function GradCAMPanel({
  response,
  fileRegions,
  fileName,
}: {
  response: DetectSynthResponse | null;
  fileRegions?: GradCamRegion[] | null;
  fileName?: string | null;
}) {
  // A file analysis is the more specific thing on screen, so it wins the panel;
  // the live stream fills it the rest of the time.
  if (fileRegions && fileRegions.length > 0) {
    return (
      <div>
        <div style={{ fontSize: 11, color: "var(--text-dim)", marginBottom: 10 }}>
          Where the model looked when it flagged{" "}
          <span style={{ color: "var(--text)" }}>{fileName}</span> — the{" "}
          {fileRegions.length} strongest moments, brightest cells first.
        </div>
        {/* Side by side, not stacked. Each map is only ~195px wide, so all
            three fit in one row — the operator compares the moments at a
            glance instead of scrolling ~790px between them. */}
        <div style={{ display: "flex", flexWrap: "wrap", gap: "var(--space-lg)" }}>
          {fileRegions.map((r) => (
            <GradCamGrid key={r.chunk_index} region={r} />
          ))}
        </div>
        <CamLegend rows={fileRegions[0].grid_rows} cols={fileRegions[0].grid_cols} />
      </div>
    );
  }

  if (!response?.explainability?.gradcam_triggered || !response.explainability.gradcam_base64) {
    return (
      <div className="gradcam-panel">
        <div className="gradcam-placeholder">
          <div>Nothing flagged yet</div>
          <div style={{ fontSize: 11, color: "var(--text-dim)", marginTop: 4 }}>
            When a call is flagged, this shows which time–frequency
            <br />
            regions drove the decision
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="gradcam-panel">
      <img
        className="gradcam-image"
        src={`data:image/png;base64,${response.explainability.gradcam_base64}`}
        alt="Grad-CAM heatmap showing the frequency bands that triggered detection"
      />
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════
// File Upload Analysis Panel
// ═══════════════════════════════════════════════════════════════

interface FileAnalysisResult {
  version: string;
  mode: string;
  filename: string;
  audio_duration_ms: number;
  total_chunks: number;
  processing_time_ms: number;
  classification: {
    verdict: string;
    alert_level: string;
    median_score: number;
    average_score: number;
    max_score: number;
  };
  // D7.10/D7.12 — the upload path decides on the SAME call-evidence layer as
  // the live path, so it reports the same evidence. Without these the panel
  // showed a verdict with nothing behind it, and a fusion bypass or an
  // evidence hold would again be invisible to the person reading the screen.
  call_evidence?: {
    mean_score: number;
    speech_chunks: number;
    chunks_required: number;
    evidence_ready: boolean;
    driven_by: "call_mean" | "insufficient_evidence";
    longest_threat_run: number;
    // D8.6 — the live path has reported these since D7.15/D7.16 and the file
    // path did not, so the console hardcoded them to 0 for uploads. An upload
    // held below the evidence minimum then rendered "NOT ENOUGH SPEECH" with a
    // blank meter, while the server held a provisional 0.6012 and 76% of
    // speech chunks above 0.5. Optional because a client may face an older
    // server; the gauge already tolerates absence.
    provisional_score?: number;
    peak_score?: number;
    strong_chunks?: number;
    strong_fraction?: number;
    pending_tier?: string;
    escalation_progress?: number;
    escalation_required?: number;
  };
  scoring_mode?: string;
  explainability: {
    gradcam_triggered: boolean;
    gradcam_base64: string | null;
    // D7.18/D7.20 — every chunk that explains the verdict, with its position
    // in the call and the map as raw cells rather than an upscaled image.
    gradcam_regions?: GradCamRegion[];
  };
  chunks: Array<{
    chunk_index: number;
    raw_score: number;
    is_speech: boolean;
    verdict: string;
    alert_level: string;
    gradcam_triggered: boolean;
  }>;
}

function FileUploadPanel({
  onResult,
}: {
  onResult: (
    r: FileAnalysisResult | null,
    name: string | null,
    peaks?: number[] | null,
    file?: File | null
  ) => void;
}) {
  const [isDragging, setIsDragging] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<FileAnalysisResult | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  // Collapsed only when there is a result to have made room FOR. An error or
  // an in-flight analysis keeps the full target, because in both of those
  // states uploading again is the likely next action.
  const collapsed = result !== null && !isAnalyzing;

  const analyzeFile = useCallback(async (file: File) => {
    setIsAnalyzing(true);
    setResult(null);
    setUploadError(null);
    onResult(null, null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(`${API_BASE_URL}/api/v1/analyze`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.error || `HTTP ${response.status}`);
      }

      const data: FileAnalysisResult = await response.json();
      setResult(data);
      // Hand the WHOLE result up. A file analysis produces every quantity the
      // console shows — chunk scores, timing, speech ratio, evidence — and the
      // dashboard was discarding all of it because the tiles were wired to the
      // streaming path alone. An upload left five zeroed metrics, a dead gauge
      // and an empty timeline next to a perfectly good verdict.
      onResult(data, file.name, await computePeaks(file), file);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Analysis failed");
    } finally {
      setIsAnalyzing(false);
    }
  }, [onResult]);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) analyzeFile(file);
  }, [analyzeFile]);

  const handleFileSelect = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) analyzeFile(file);
  }, [analyzeFile]);

  return (
    <div className="card" style={{ flex: "0 0 auto" }}>
      <div className="card__header">
        <div className="card__title">File analysis<span className="card__note">direct audio · no acoustic channel</span></div>
      </div>
      <div className="card__body" style={{ padding: "var(--space-md)" }}>
        {/* Drop Zone */}
        <div
          className={`upload-zone ${isDragging ? "upload-zone--active" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          style={{
            border: `2px dashed ${isDragging ? "var(--accent-primary)" : "rgba(148,163,184,0.2)"}`,
            borderRadius: "var(--radius-md)",
            // D8.7 — collapse once a result exists. A 200px "Drop audio file
            // here" target is the right size when it is the only thing to do
            // and dead space the moment it is not: after an analysis it sat
            // between the waveform and the verdict, pushing the verdict — the
            // one thing anyone is looking for — below the fold. It stays a
            // full drop target and click target at either size; only the
            // padding and the contents change.
            padding: collapsed ? "var(--space-sm) var(--space-md)" : "var(--space-lg)",
            textAlign: "center",
            cursor: "pointer",
            background: isDragging ? "rgba(99,102,241,0.05)" : "transparent",
            transition: "all 0.2s ease",
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".wav,.mp3,.flac,.ogg,.m4a"
            onChange={handleFileSelect}
            style={{ display: "none" }}
          />
          {isAnalyzing ? (
            <div style={{ color: "var(--accent-primary)" }}>
              <div>Analyzing audio through telephony pipeline...</div>
            </div>
          ) : collapsed ? (
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                gap: "var(--space-sm)",
                color: "var(--text-dim)",
                fontSize: 12,
              }}
            >
              <span style={{ opacity: 0.7 }}>analyzed</span>
              <span
                style={{
                  color: "var(--text-secondary)",
                  fontFamily: "var(--font-mono)",
                  maxWidth: 280,
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
              >
                {result!.filename}
              </span>
              <span style={{ opacity: 0.5 }}>·</span>
              <span style={{ color: "var(--accent-primary)" }}>
                analyze another file
              </span>
            </div>
          ) : (
            <div style={{ color: "var(--text-dim)" }}>
              <div style={{ fontSize: 24, marginBottom: 8 }}>📤</div>
              <div style={{ fontSize: 13 }}>
                Drop audio file here or click to upload
              </div>
              <div style={{ fontSize: 11, marginTop: 4, opacity: 0.7 }}>
                WAV · MP3 · FLAC · OGG · M4A
              </div>
            </div>
          )}
        </div>

        {/* Upload Error */}
        {uploadError && (
          <div style={{
            marginTop: "var(--space-sm)",
            padding: "var(--space-sm)",
            background: "rgba(239,68,68,0.1)",
            border: "1px solid rgba(239,68,68,0.2)",
            borderRadius: "var(--radius-sm)",
            color: "var(--threat-synthetic)",
            fontSize: 12,
            fontFamily: "var(--font-mono)",
          }}>
            ⚠️ {uploadError}
          </div>
        )}

        {/* Analysis Result */}
        {result && (
          <div style={{ marginTop: "var(--space-md)" }}>
            {/* Verdict Banner */}
            <div style={{
              padding: "var(--space-md)",
              borderRadius: "var(--radius-md)",
              background: `${getVerdictColor(result.classification.verdict)}1a`,
              border: `1px solid ${getVerdictColor(result.classification.verdict)}40`,
              textAlign: "center",
              marginBottom: "var(--space-md)",
            }}>
              <div style={{
                fontSize: 28,
                fontWeight: 700,
                color: getVerdictColor(result.classification.verdict),
                fontFamily: "var(--font-mono)",
              }}>
                {getVerdictIcon(result.classification.verdict)}{" "}
                {getVerdictLabel(result.classification.verdict)}
              </div>
              {/* Lead with the number that DECIDES. This panel headlined
                  "Median Score" while the verdict came from the call mean —
                  the same disconnect that made the live gauge unreadable
                  (D7.12). Median and max are diagnostics and read as such. */}
              <div style={{
                fontSize: 13,
                color: "var(--text-secondary)",
                marginTop: 6,
                fontFamily: "var(--font-mono)",
              }}>
                call mean{" "}
                <strong style={{ color: getVerdictColor(result.classification.verdict) }}>
                  {(result.call_evidence
                    ? result.call_evidence.mean_score
                    : result.classification.median_score
                  ).toFixed(4)}
                </strong>
                {result.call_evidence && (
                  <>
                    {" · "}
                    {result.call_evidence.speech_chunks}/{result.call_evidence.chunks_required} speech chunks
                    {result.call_evidence.driven_by === "insufficient_evidence" && (
                      <span style={{ color: "var(--threat-suspicious)" }}>
                        {" "}· held: not enough evidence
                      </span>
                    )}
                  </>
                )}
              </div>
              <div style={{
                fontSize: 11,
                color: "var(--text-dim)",
                marginTop: 4,
                fontFamily: "var(--font-mono)",
              }}>
                median {result.classification.median_score.toFixed(3)}
                {" · "}max {result.classification.max_score.toFixed(3)}
                {" · "}{result.total_chunks} chunks
                {" · "}{result.processing_time_ms.toFixed(0)} ms
                {result.scoring_mode && ` · ${result.scoring_mode}`}
              </div>
            </div>

            {/* Grad-CAM lives in its own card below — see GradCAMPanel.
                Stacking full-width heatmaps inside the upload results pushed
                the actual result off-screen and left the panel titled
                "Grad-CAM" permanently empty. */}
            {/* Per-Chunk Breakdown */}
            <div style={{ fontSize: 12, color: "var(--text-dim)", marginBottom: 6 }}>
              Per-Chunk Scores ({result.filename})
            </div>
            <div style={{
              display: "flex",
              gap: 2,
              alignItems: "end",
              height: 60,
              background: "var(--bg-elevated)",
              borderRadius: "var(--radius-sm)",
              padding: "4px",
              overflow: "hidden",
            }}>
              {result.chunks.map((c) => (
                <div
                  key={c.chunk_index}
                  title={`Chunk ${c.chunk_index}: ${(c.raw_score * 100).toFixed(1)}% (${c.verdict})`}
                  style={{
                    flex: 1,
                    minWidth: 3,
                    height: `${Math.max(4, c.raw_score * 100)}%`,
                    background: getVerdictColor(c.verdict),
                    borderRadius: 2,
                    opacity: 0.85,
                    transition: "height 0.3s ease",
                  }}
                />
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════
// ═══════════════════════════════════════════════════════════════
// Main Dashboard Page
// ═══════════════════════════════════════════════════════════════

// ═══════════════════════════════════════════════════════════════
// Call History — the audit trail, made visible
// ═══════════════════════════════════════════════════════════════
//
// D8.4 gave the system a database and two endpoints, and then nothing in the
// console ever read them. An audit trail nobody can open is indistinguishable
// from no audit trail: the entire justification for persisting a call is being
// able to answer "show me that call" afterwards, and until this panel existed
// that question had no answer outside curl.
//
// Read-only by construction. Nothing here re-runs, re-scores or deletes a
// call. History is evidence, and evidence the console can edit is not evidence.
//
// DEGRADES, NEVER BLOCKS. DB_PATH may be empty (persistence off by design),
// the backend may be unreachable, the table may simply be empty. Those are
// three different messages, and none of them is allowed to interfere with live
// detection — which is the part that matters and does not depend on any of it.

type CallSummary = {
  id: string;
  source: "live" | "file";
  filename: string | null;
  started_at: string;
  duration_ms: number;
  total_chunks: number;
  speech_chunks: number;
  call_mean: number;
  peak_score: number;
  verdict: string;
  alert_level: string;
  scoring_mode: string;
  channel_profile: string;
};

type CallDetail = CallSummary & {
  chunks: { chunk_index: number; raw_score: number; is_speech: number }[];
  evidence_regions: {
    chunk_index: number;
    t_start_ms: number;
    t_end_ms: number;
    score: number;
  }[];
};

// started_at is written as ISO-8601 with an explicit +00:00 offset, so Date
// parses it as UTC rather than guessing local time.
function relativeTime(iso: string): string {
  const t = new Date(iso).getTime();
  if (!Number.isFinite(t)) return "—";
  const s = Math.max(0, (Date.now() - t) / 1000);
  if (s < 45) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}

function callLabel(c: CallSummary): string {
  if (c.source === "file") return c.filename ?? "uploaded file";
  return "live call";
}

// The score trajectory of a finished call, drawn from the persisted per-chunk
// rows. This is what makes storing them worth the disk: a call mean says the
// verdict, the trajectory says WHEN it turned — a spike at second 3 and a
// sustained climb from second 20 produce the same mean and are not the same
// call. Evidence regions are marked so the Grad-CAM moments line up with it.
function ScoreTrace({ detail }: { detail: CallDetail }) {
  const W = 300;
  const H = 44;
  const chunks = detail.chunks;
  if (chunks.length < 2) return null;

  const ceiling = Math.max(0.6, detail.peak_score * 1.1);
  const x = (i: number) => (i / (chunks.length - 1)) * W;
  const y = (v: number) => H - Math.min(v / ceiling, 1) * (H - 3) - 1.5;

  const pts = chunks.map((c, i) => `${x(i).toFixed(1)},${y(c.raw_score).toFixed(1)}`).join(" ");
  const meanY = y(detail.call_mean);
  const flagged = new Set(detail.evidence_regions.map((r) => r.chunk_index));
  const color = getVerdictColor(detail.verdict);

  return (
    <svg
      className="history__trace"
      viewBox={`0 0 ${W} ${H}`}
      preserveAspectRatio="none"
      role="img"
      aria-label={`Score trajectory across ${chunks.length} chunks`}
    >
      {/* the value the verdict was actually decided on */}
      <line
        x1={0}
        y1={meanY}
        x2={W}
        y2={meanY}
        stroke={color}
        strokeWidth={1}
        strokeDasharray="3 3"
        opacity={0.45}
        vectorEffect="non-scaling-stroke"
      />
      <polyline
        points={pts}
        fill="none"
        stroke={color}
        strokeWidth={1.25}
        opacity={0.85}
        vectorEffect="non-scaling-stroke"
      />
      {chunks.map((c, i) =>
        flagged.has(c.chunk_index) ? (
          <circle key={c.chunk_index} cx={x(i)} cy={y(c.raw_score)} r={2.4} fill={color} />
        ) : null
      )}
    </svg>
  );
}

function CallHistoryPanel({ refreshToken }: { refreshToken: number }) {
  const [calls, setCalls] = useState<CallSummary[]>([]);
  const [state, setState] = useState<"loading" | "ready" | "unreachable">("loading");
  const [openId, setOpenId] = useState<string | null>(null);
  const [detail, setDetail] = useState<CallDetail | null>(null);
  const [detailBusy, setDetailBusy] = useState(false);

  useEffect(() => {
    const ctrl = new AbortController();
    fetch(`${API_BASE_URL}/api/v1/calls?limit=25`, { signal: ctrl.signal })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d: { calls?: CallSummary[] }) => {
        setCalls(d.calls ?? []);
        setState("ready");
      })
      .catch((e: Error) => {
        if (e.name !== "AbortError") setState("unreachable");
      });
    return () => ctrl.abort();
  }, [refreshToken]);

  // Detail is fetched on demand rather than joined into the list: a call
  // carries up to a few hundred chunk rows, and the list shows 25 of them.
  const toggle = useCallback(
    (id: string) => {
      if (openId === id) {
        setOpenId(null);
        setDetail(null);
        return;
      }
      setOpenId(id);
      setDetail(null);
      setDetailBusy(true);
      fetch(`${API_BASE_URL}/api/v1/calls/${encodeURIComponent(id)}`)
        .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
        .then((d: CallDetail) => setDetail(d))
        .catch(() => setDetail(null))
        .finally(() => setDetailBusy(false));
    },
    [openId]
  );

  let body: React.ReactNode;
  if (state === "loading") {
    body = <div className="history__note">Loading…</div>;
  } else if (state === "unreachable") {
    body = (
      <div className="history__note">
        History unavailable — the API is unreachable. Live detection is
        unaffected.
      </div>
    );
  } else if (calls.length === 0) {
    body = (
      <div className="history__note">
        No calls recorded yet. Every completed call — live or uploaded — is
        written here with its scores and evidence.
      </div>
    );
  } else {
    body = (
      <div className="history">
        {calls.map((c) => {
          const open = openId === c.id;
          return (
            <div key={c.id} className={`history-item${open ? " history-item--open" : ""}`}>
              <button
                className="history-row"
                onClick={() => toggle(c.id)}
                aria-expanded={open}
                title={`${c.verdict} · ${callLabel(c)}`}
              >
                <span
                  className="history-row__dot"
                  style={{ color: getVerdictColor(c.verdict) }}
                  aria-hidden="true"
                >
                  {getVerdictIcon(c.verdict)}
                </span>
                <span className="history-row__main">
                  <span className="history-row__label">{callLabel(c)}</span>
                  <span className="history-row__meta">
                    {relativeTime(c.started_at)} · {c.speech_chunks} speech ·{" "}
                    {(c.duration_ms / 1000).toFixed(0)}s
                  </span>
                </span>
                <span
                  className="history-row__score"
                  style={{ color: getVerdictColor(c.verdict) }}
                >
                  {c.call_mean.toFixed(4)}
                </span>
              </button>

              {open && (
                <div className="history-detail">
                  {detailBusy && <div className="history__note">Loading call…</div>}
                  {!detailBusy && !detail && (
                    <div className="history__note">Could not load this call.</div>
                  )}
                  {!detailBusy && detail && (
                    <>
                      <div className="history-detail__verdict">
                        <span style={{ color: getVerdictColor(detail.verdict) }}>
                          {getVerdictLabel(detail.verdict)}
                        </span>
                        <span className="history-detail__mode">
                          {detail.scoring_mode} · {detail.channel_profile}
                        </span>
                      </div>

                      <ScoreTrace detail={detail} />

                      <dl className="history-detail__grid">
                        <div>
                          <dt>call mean</dt>
                          <dd>{detail.call_mean.toFixed(4)}</dd>
                        </div>
                        <div>
                          <dt>peak</dt>
                          <dd>{detail.peak_score.toFixed(4)}</dd>
                        </div>
                        <div>
                          <dt>speech</dt>
                          <dd>
                            {detail.speech_chunks}/{detail.total_chunks}
                          </dd>
                        </div>
                        <div>
                          <dt>chunks stored</dt>
                          <dd>{detail.chunks.length}</dd>
                        </div>
                      </dl>

                      {detail.evidence_regions.length > 0 ? (
                        <div className="history-detail__evidence">
                          <div className="history-detail__evidence-title">
                            Evidence — strongest moments
                          </div>
                          {detail.evidence_regions.map((r) => (
                            <div key={r.chunk_index} className="history-evidence-row">
                              <span>
                                {(r.t_start_ms / 1000).toFixed(1)}s –{" "}
                                {(r.t_end_ms / 1000).toFixed(1)}s
                              </span>
                              <span style={{ color: getVerdictColor(detail.verdict) }}>
                                {r.score.toFixed(4)}
                              </span>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <div className="history__note history__note--tight">
                          No evidence regions — Grad-CAM runs only on flagged
                          calls.
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    );
  }

  return (
    <div className="card" style={{ flex: "0 0 auto", minHeight: 0 }}>
      <div className="card__header">
        <div className="card__title">Call history</div>
        <div className="card__note">
          {state === "ready" && calls.length > 0 ? `${calls.length} recent` : "audit trail"}
        </div>
      </div>
      {body}
    </div>
  );
}

export default function Dashboard() {
  const {
    status,
    latestResponse,
    events,
    error,
    chunksSent,
    audioLevel,
    sessionPeaks,
    sessionAudio,
    start,
    stop,
    analyserRef,
  } = useDetectSynthStream();

  const isConnected = status === "connected";

  // ─── The console has TWO sources, and exactly one is in focus ───────
  //
  // D7.21 — every tile, the gauge and the timeline read `latestResponse`,
  // which only the WebSocket ever sets. So an upload produced a correct
  // verdict surrounded by THREAT SCORE 0.0000, RAW CNN 0.0000, SPEECH 0.0%,
  // LATENCY 0.0ms, CHUNKS 0, a dead gauge and "No Speech Detected Yet" — a
  // console that looks broken next to an answer that is right.
  //
  // A live stream wins when it is connected (it is the thing happening now);
  // otherwise the most recent file analysis drives the console. `source` is
  // rendered, never inferred, so nobody has to guess which run they are
  // reading.
  const [fileResult, setFileResult] = useState<FileAnalysisResult | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [filePeaks, setFilePeaks] = useState<number[] | null>(null);
  // The File itself, kept so the waveform can play it back locally. It is a
  // reference, not a copy, and it never leaves the browser for playback.
  const [fileBlob, setFileBlob] = useState<File | null>(null);
  // D7.25 — which analysis the console is showing, decided by what the user
  // last did rather than by what happens to be non-null. Without this, ending
  // a live call handed the whole console back to a file uploaded ten minutes
  // earlier, because `fileResult` was still set. A live run stays on screen
  // after Stop until a new run — live or file — replaces it.
  //
  // Declared before handleFileResult, not just above it stylistically: the
  // callback closes over setFocus, and react-hooks/immutability flags a
  // reference that appears above its own declaration in source order even
  // though the closure only resolves it later, at call time.
  const [focus, setFocus] = useState<"live" | "file">("file");
  // D8.5 — the history panel re-reads whenever a call that could have added a
  // row finishes. Kept as a token rather than a poll: this data only changes
  // when THIS console causes it to change, so an interval would be a request
  // per tick to learn nothing.
  const [historyToken, setHistoryToken] = useState(0);
  const refreshHistory = useCallback(() => setHistoryToken((n) => n + 1), []);
  const handleFileResult = useCallback(
    (
      r: FileAnalysisResult | null,
      name: string | null,
      peaks?: number[] | null,
      f?: File | null
    ) => {
      setFileResult(r);
      setFileName(name);
      setFilePeaks(peaks ?? null);
      setFileBlob(f ?? null);
      if (r) {
        setFocus("file");
        refreshHistory();
      }
    },
    [refreshHistory]
  );
  // The live path commits its row at WebSocket teardown — server-side, and
  // strictly after the client has already seen `status` leave "connected". A
  // fetch fired on that transition races the commit and reads a table without
  // the call that just ended, so it waits. Only after a real session, never on
  // mount.
  const everConnected = useRef(false);
  useEffect(() => {
    if (status === "connected") {
      everConnected.current = true;
      return;
    }
    if (!everConnected.current) return;
    everConnected.current = false;
    const id = setTimeout(refreshHistory, 700);
    return () => clearTimeout(id);
  }, [status, refreshHistory]);
  const source: "live" | "file" | "idle" = isConnected
    ? "live"
    : focus === "live" && latestResponse
    ? "live"
    : fileResult
    ? "file"
    : "idle";
  const fileRegions = fileResult?.explainability?.gradcam_regions ?? null;
  // D7.23 — the live path now emits the same region shape as the file path,
  // so the Grad-CAM card and the waveform render either source with one code
  // path instead of two.
  const liveRegions =
    (latestResponse?.explainability as { gradcam_regions?: GradCamRegion[] })
      ?.gradcam_regions ?? [];
  const shownRegions = source === "file" ? fileRegions ?? [] : liveRegions;

  const isSpeech = latestResponse?.vad?.is_speech ?? false;
  // D7.12 — THE VERDICT IS NOT GATED ON isSpeech.
  //
  // It was, and that single ternary overrode the server on every silent chunk:
  //
  //     const verdict = isSpeech ? response.verdict : "GENUINE";
  //
  // A verdict is a statement about the CALL, not about the current 500 ms. The
  // server holds EMERGENCY through pauses deliberately (D7.9) — measured, it
  // held EMERGENCY for 12 consecutive chunks including four silent ones. The
  // UI rewrote every one of those to GENUINE, and because two sessions happened
  // to end on a silent chunk, the final screen read GENUINE while the server
  // had been screaming EMERGENCY the entire time.
  //
  // The client was overruling the detector and displaying its own opinion.
  const verdict = latestResponse?.classification?.verdict || "GENUINE";

  // The per-chunk scores DO stay gated: they describe this chunk, and a chunk
  // of silence genuinely has no score. Only the call-level verdict persists.
  const rawScore = isSpeech ? (latestResponse?.classification?.raw_score ?? 0) : 0;
  const smoothedScore = isSpeech ? (latestResponse?.classification?.smoothed_score ?? 0) : 0;

  // D7.12 — the gauge follows the CALL MEAN, the value classify_call_verdict
  // actually decides on. It is NOT gated on isSpeech: the running mean is a
  // property of the call so far, and blanking it during every pause was what
  // made the meter look dead. Falls back to the chunk score only if an older
  // server does not send call_evidence.
  const ev = latestResponse?.call_evidence;
  const callMean = ev?.mean_score ?? smoothedScore;
  const speechChunks = ev?.speech_chunks ?? 0;
  const minRequired = ev?.chunks_required ?? 30;
  const committed = ev?.driven_by === "call_mean";
  const pendingTier = ev?.pending_tier ?? "GENUINE";
  const escProgress = ev?.escalation_progress ?? 0;
  const escRequired = ev?.escalation_required ?? 5;
  const peakScore = ev?.peak_score ?? 0;
  const provisional = ev?.provisional_score ?? 0;
  const strongFraction = ev?.strong_fraction ?? 0;

  // D7.12 — follow the newest event, but only when the user is already at the
  // bottom. Yanking the view down while someone is scrolled up reading history
  // is the other half of the same UX bug.
  const timelineRef = useRef<HTMLDivElement>(null);
  const speechEvents = events.filter((e) => e.isSpeech);
  useEffect(() => {
    const el = timelineRef.current;
    if (!el) return;
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 60;
    if (nearBottom) el.scrollTop = el.scrollHeight;
  }, [speechEvents.length]);
  const speechProb = latestResponse?.vad?.speech_probability ?? 0;
  const processingMs = latestResponse?.processing_time_ms ?? 0;
  const device = latestResponse?.device_info?.compute_device ?? "—";

  // D7.12 — colour follows the verdict, not the current chunk's speech flag.
  // Gated on isSpeech it dropped to grey on every pause, so a live EMERGENCY
  // visibly "switched off" each time the caller drew breath. Grey now means
  // only one thing: not connected.
  const verdictColor = isConnected ? getVerdictColor(verdict) : "#64748b";

  // ─── View model: whichever source is in focus fills the console ─────
  //
  // The metric SEMANTICS differ between a stream and a batch, so the labels
  // change with the source rather than quietly reusing streaming words for
  // batch numbers. "Latency 2395ms" would be a lie about per-chunk cost;
  // "avg/chunk 55.7ms" is the same measurement told truthfully.
  const fc = fileResult?.classification;
  const fev = fileResult?.call_evidence;
  const fileSpeechRatio =
    fileResult && fileResult.total_chunks > 0
      ? (fev?.speech_chunks ?? 0) / fileResult.total_chunks
      : 0;
  const filePerChunkMs =
    fileResult && fileResult.total_chunks > 0
      ? fileResult.processing_time_ms / fileResult.total_chunks
      : 0;

  const view =
    source === "file" && fileResult
      ? {
          verdict: fc!.verdict,
          threat: fev?.mean_score ?? fc!.average_score,
          threatLabel: "Call Mean",
          raw: fc!.max_score,
          rawLabel: "Peak CNN Score",
          speech: fileSpeechRatio,
          speechLabel: "Speech Ratio",
          ms: filePerChunkMs,
          msLabel: "Latency / chunk",
          chunks: fileResult.total_chunks,
          speechChunks: fev?.speech_chunks ?? 0,
          required: fev?.chunks_required ?? 30,
          committed: (fev?.evidence_ready ?? false) === true,
          peak: fev?.peak_score ?? fc!.max_score,
          // D8.6 — read from the response instead of being zeroed. This is
          // what turns "NOT ENOUGH SPEECH" from a blank refusal into a stated
          // one: the meter shows the provisional read, dimmed and labelled.
          provisional: fev?.provisional_score ?? 0,
          strongFraction: fev?.strong_fraction ?? 0,
          // D8.6 — these were read straight off the LIVE `call_evidence` no
          // matter which source was in focus, so a file view could inherit a
          // stale "confirming SYNTHETIC · 3/5" countdown from a call that had
          // already ended. The file path reports its own; use them.
          pendingTier: fev?.pending_tier ?? "GENUINE",
          escProgress: fev?.escalation_progress ?? 0,
          escRequired: fev?.escalation_required ?? 5,
        }
      : {
          verdict,
          threat: callMean,
          threatLabel: "Threat Score",
          raw: rawScore,
          rawLabel: "Raw CNN Score",
          speech: speechProb,
          speechLabel: "Speech Probability",
          ms: processingMs,
          msLabel: "Latency",
          chunks: chunksSent,
          speechChunks,
          required: minRequired,
          committed,
          peak: peakScore,
          provisional,
          strongFraction,
          pendingTier,
          escProgress,
          escRequired,
        };

  const viewColor =
    source === "idle" ? "#64748b" : getVerdictColor(view.verdict);

  // Timeline rows for a file: one per SPEECH chunk, timestamped by its
  // position in the recording rather than by wall clock — a file has no
  // "now", and showing the upload time for every chunk would be noise.
  const fileEvents: TimelineEvent[] = useMemo(() => {
    if (!fileResult) return [];
    const chunkMs = 500;
    return fileResult.chunks
      .filter((c) => c.is_speech)
      .map((c) => ({
        id: `file-${c.chunk_index}`,
        verdict: c.verdict,
        score: c.raw_score,
        timestamp: new Date(Date.UTC(1970, 0, 1, 0, 0, 0, (c.chunk_index - 1) * chunkMs)),
        isSpeech: true,
      }))
      .reverse();
  }, [fileResult]);

  const shownEvents = source === "file" ? fileEvents : speechEvents;

  return (
    <div className="dashboard">
      {/* ─── Header ────────────────────────────────────────── */}
      <header className="header">
        <div className="header__brand">
          <div className="header__logo">DS</div>
          <div>
            <div className="header__title">Detect-Synth</div>
            <div className="header__subtitle">
              Security Operations Console
            </div>
          </div>
        </div>
        <div className="header__status">
          <div
            className={`status-badge status-badge--${status}`}
          >
            <div
              className={`status-dot ${isConnected ? "status-dot--pulse" : ""}`}
            />
            {status === "connected"
              ? "LIVE"
              : status === "connecting"
                ? "CONNECTING..."
                : "OFFLINE"}
          </div>
          {isConnected && (
            <div className="status-badge">
              🖥️ {device}
            </div>
          )}
          {!isConnected ? (
            <button
              className="btn btn--primary"
              onClick={() => {
                setFocus("live");
                start();
              }}
              disabled={status === "connecting"}
            >
              {status === "connecting" ? "Connecting\u2026" : "Start monitoring"}
            </button>
          ) : (
            <button className="btn btn--danger" onClick={stop}>
              Stop
            </button>
          )}
        </div>
      </header>

      {/* ─── Metrics Row ──────────────────────────────────── */}
      <div className="metrics-row" style={{ padding: "var(--space-lg) var(--space-lg) 0" }}>
        <MetricCard
          label={view.threatLabel}
          value={view.threat.toFixed(4)}
          colorClass={`metric-card__value--${getVerdictClass(view.verdict)}`}
        />
        <MetricCard label={view.rawLabel} value={view.raw.toFixed(4)} />
        <MetricCard
          label={view.speechLabel}
          value={`${(view.speech * 100).toFixed(1)}%`}
        />
        <MetricCard
          label={view.msLabel}
          value={`${view.ms.toFixed(1)}ms`}
          colorClass={
            view.ms > 50
              ? "metric-card__value--suspicious"
              : "metric-card__value--genuine"
          }
        />
        <MetricCard label="Chunks Processed" value={view.chunks.toString()} />
      </div>

      {/* ─── Main Grid ─────────────────────────────────────── */}
      <div className="main-grid">

        {/* ─── Left Column: Waveform + File Upload + Grad-CAM ── */}
        <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-md)", minHeight: 0, overflow: "auto" }}>
          {/* Waveform Card */}
          <div className="card" style={{ flex: "0 0 auto" }}>
            <div className="card__header">
              <div className="card__title">
                {source === "file" ? `Audio — ${fileName ?? "file"}` : "Live audio"}
              </div>
              {isConnected && (
                <div style={{
                  width: 60,
                  height: 6,
                  borderRadius: "var(--radius-full)",
                  background: "var(--bg-elevated)",
                  overflow: "hidden",
                }}>
                  <div style={{
                    width: `${audioLevel * 100}%`,
                    height: "100%",
                    background: verdictColor,
                    borderRadius: "var(--radius-full)",
                    transition: "width 0.1s ease",
                  }} />
                </div>
              )}
            </div>
            <div className="card__body">
              {isConnected ? (
                <WaveformVisualizer
                  analyserRef={analyserRef}
                  isActive={isConnected}
                  verdictColor={verdictColor}
                />
              ) : source === "file" && filePeaks && fileResult ? (
                <FileWaveform
                  file={fileBlob}
                  peaks={filePeaks}
                  durationMs={fileResult.audio_duration_ms}
                  regions={fileRegions ?? []}
                  color={viewColor}
                />
              ) : source === "live" && sessionPeaks.length > 0 ? (
                // The call that just ended, replayable. The audio is rebuilt in
                // the browser from the exact frames that were scored (D7.26),
                // so a flagged band plays the same 500 ms the model judged —
                // not a re-decode that might differ by a sample.
                <FileWaveform
                  file={sessionAudio}
                  peaks={sessionPeaks}
                  durationMs={sessionPeaks.length * 500}
                  regions={liveRegions}
                  color={viewColor}
                />
              ) : (
                <div className="empty-state" style={{ padding: "var(--space-xl)" }}>
                  <div className="empty-state__title">
                    {source === "file" ? "Waveform unavailable" : "Microphone Inactive"}
                  </div>
                  <div className="empty-state__desc">
                    {source === "file"
                      ? "This browser could not decode the file for display — the analysis above is unaffected."
                      : "Click \u201CStart Monitoring\u201D to begin real-time voice deepfake detection, or upload a file below"}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* File Upload Analysis Panel */}
          <FileUploadPanel onResult={handleFileResult} />

          {/* Grad-CAM Card */}
          <div className="card" style={{ flex: "0 0 auto" }}>
            <div className="card__header">
              <div className="card__title">Grad-CAM</div>
            </div>
            <div className="card__body">
              <GradCAMPanel
                response={latestResponse}
                fileRegions={shownRegions}
                fileName={source === "file" ? fileName : "this call"}
              />
            </div>
          </div>

          {/* Error Banner */}
          {error && (
            <div
              style={{
                padding: "var(--space-md)",
                background: "rgba(239, 68, 68, 0.1)",
                border: "1px solid rgba(239, 68, 68, 0.2)",
                borderRadius: "var(--radius-md)",
                color: "var(--threat-synthetic)",
                fontSize: 12,
                fontFamily: "var(--font-mono)",
                textAlign: "center",
              }}
            >
              ⚠️ {error}
            </div>
          )}
        </div>

        {/* ─── Sidebar (Right Column) ──────────────────────── */}
        <div className="sidebar">
          {/* Threat Gauge */}
          <div className="card">
            <div className="card__header">
              <div className="card__title">Threat level</div>
              <div
                style={{
                  fontSize: 10,
                  fontFamily: "var(--font-mono)",
                  color: "var(--text-dim)",
                  letterSpacing: "0.06em",
                }}
              >
                {source === "live" ? "LIVE MIC" : source === "file" ? "FILE" : "IDLE"}
              </div>
            </div>
            <ThreatGauge
              score={view.threat}
              verdict={view.verdict}
              speechChunks={view.speechChunks}
              minRequired={view.required}
              committed={view.committed}
              pendingTier={view.pendingTier}
              escProgress={view.escProgress}
              escRequired={view.escRequired}
              peakScore={view.peak}
              strongFraction={view.strongFraction}
              provisional={view.provisional}
              source={source}
            />
          </div>

          {/* Event Timeline */}
          <div className="card" style={{ flex: 1, overflow: "hidden", display: "flex", flexDirection: "column" }}>
            <div className="card__header">
              <div className="card__title">Events</div>
              <div style={{ fontSize: 11, color: "var(--text-dim)", fontFamily: "var(--font-mono)" }}>
                {shownEvents.length} events
                {source === "file" && (
                  <span style={{ opacity: 0.55 }}> · {fileName}</span>
                )}
              </div>
            </div>
            <div className="timeline" ref={timelineRef}>
              {shownEvents.length === 0 ? (
                <div className="empty-state">
                  <div className="empty-state__title">No Speech Detected Yet</div>
                  <div className="empty-state__desc">
                    Start monitoring, or upload a file — only voice events
                    appear here
                  </div>
                </div>
              ) : (
                shownEvents.map((event) => (
                  <TimelineEventRow key={event.id} event={event} />
                ))
              )}
            </div>
          </div>

          {/* Call history — D8.4's audit trail, made visible */}
          <CallHistoryPanel refreshToken={historyToken} />
        </div>
      </div>
    </div>
  );
}
