"use client";

import { useRef, useState, useCallback, useEffect } from "react";

// ═══════════════════════════════════════════════════════════════
// Types — Mirrors the backend JSON response schema exactly
// ═══════════════════════════════════════════════════════════════

export interface DetectSynthResponse {
  version: string;
  session_id: string;
  timestamp_utc: string;
  chunk_index: number;
  processing_time_ms: number;
  vad: {
    is_speech: boolean;
    speech_probability: number;
  };
  classification: {
    verdict: "GENUINE" | "SUSPICIOUS" | "SYNTHETIC" | "EMERGENCY";
    raw_score: number;
    smoothed_score: number;
    is_smoothed: boolean;
    alert_level: string;
    threshold_config: {
      emergency: number;
      synthetic: number;
      gradcam: number;
    };
  };
  // D7.12 — the number that ACTUALLY decides the verdict.
  //
  // The server has emitted this since D7.9; the client never read it. So the
  // gauge showed `smoothed_score`, a per-chunk value that is forced to 0 on
  // every VAD-gated silence chunk — 21 of 62 chunks in a measured session — and
  // the meter therefore snapped to zero constantly while the verdict was driven
  // by something the UI never displayed.
  //
  // Same failure as D7.10 and D7.11, now in the client: the surface that
  // reports on the system was showing a number that decides nothing.
  call_evidence?: {
    mean_score: number;
    speech_chunks: number;
    // D7.14 — `chunks_required` is the server's name on BOTH paths. This type
    // said `min_required`, which the WebSocket never sent, so it always read
    // undefined and silently fell back to a hardcoded 30. It happened to be
    // right, which is why it went unnoticed.
    chunks_required: number;
    evidence_ready: boolean;
    // The SECOND hold. Clearing chunks_required only makes the verdict
    // eligible; the tier must then hold for escalation_required chunks before
    // it is shown. A call that ends in between displays GENUINE while the
    // engine has already decided otherwise.
    pending_tier: string;
    escalation_progress: number;
    escalation_required: number;
    // D7.15 — capture quality, reported but never used to decide. A weak
    // acoustic capture and a genuine caller produce the same low score, and
    // without this you cannot tell them apart until the take is already spent.
    provisional_score: number;
    peak_score: number;
    strong_chunks: number;
    strong_fraction: number;
    driven_by: "call_mean" | "insufficient_evidence";
  };
  explainability: {
    gradcam_triggered: boolean;
    gradcam_base64: string | null;
  };
  device_info: {
    compute_device: string;
    model_precision: string;
  };
}

export type ConnectionStatus = "disconnected" | "connecting" | "connected";

export interface StreamState {
  status: ConnectionStatus;
  latestResponse: DetectSynthResponse | null;
  events: TimelineEvent[];
  error: string | null;
  chunksSent: number;
  audioLevel: number;
  // D7.25 — one amplitude peak per SENT chunk, so a finished session still has
  // a waveform to look at. The live visualizer is driven by the AnalyserNode,
  // which dies with the microphone: on Stop the card fell straight back to
  // "Microphone Inactive" and the call you had just run vanished, while the
  // verdict, metrics and timeline all stayed. This is indexed by sent chunk,
  // the same axis the server counts on, so Grad-CAM regions land in the right
  // place on it.
  sessionPeaks: number[];
  // D7.26 — the finished call as a playable WAV, assembled in the browser from
  // the exact int16 frames that were sent for scoring. Same bytes the model
  // saw, so the flagged bands line up with what you hear to the sample. Never
  // uploaded, never persisted; replaced on the next session.
  sessionAudio: File | null;
}

// A live call is capped at this many 500 ms frames of retained audio (10
// minutes at the current contract, ~19 MB of int16). Past the cap scoring
// continues untouched — only the recording stops growing, so a long-running
// monitor cannot quietly consume the tab's memory.
const MAX_RECORD_CHUNKS = 1200;

// Minimal RIFF/PCM container around frames we already hold. No encoder, no
// dependency: the frames are already int16 mono at a known rate, which is
// exactly what a WAV header describes.
function framesToWavFile(
  frames: Int16Array[],
  sampleRate: number,
  name: string
): File | null {
  if (frames.length === 0) return null;
  const total = frames.reduce((n, f) => n + f.length, 0);
  const buf = new ArrayBuffer(44 + total * 2);
  const view = new DataView(buf);
  const ascii = (off: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };
  ascii(0, "RIFF");
  view.setUint32(4, 36 + total * 2, true);
  ascii(8, "WAVE");
  ascii(12, "fmt ");
  view.setUint32(16, 16, true);       // PCM chunk size
  view.setUint16(20, 1, true);        // format = PCM
  view.setUint16(22, 1, true);        // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true);        // block align
  view.setUint16(34, 16, true);       // bits per sample
  ascii(36, "data");
  view.setUint32(40, total * 2, true);
  let off = 44;
  for (const f of frames) {
    for (let i = 0; i < f.length; i++, off += 2) view.setInt16(off, f[i], true);
  }
  return new File([buf], name, { type: "audio/wav" });
}

export interface TimelineEvent {
  id: string;
  verdict: string;
  score: number;
  timestamp: Date;
  isSpeech: boolean;
}

// ═══════════════════════════════════════════════════════════════
// Configuration
// ═══════════════════════════════════════════════════════════════

// Backend WebSocket URL. Sourced from NEXT_PUBLIC_WS_URL at build time so the
// same bundle can target localhost in dev and a real host in prod without a
// code edit. Falls back to the local dev default when the env var is unset.
const BACKEND_WS_URL =
  process.env.NEXT_PUBLIC_WS_URL ?? "ws://localhost:8000/ws/v1/firewall";
const BACKEND_API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
// Fallbacks only. The LIVE values come from GET /config so the client always
// matches whatever the server is actually running (DECISION.md D1.2, D5.8, D6.5).
//
// This stopped being cosmetic when the model moved to 16 kHz: a client hardcoded
// to 8 kHz would send 4,000-sample frames to a server expecting 8,000, and the
// frame-size guard would reject every frame. Worse, if the sizes happened to
// line up, it would feed the model audio at half the sample rate it was trained
// on — silently, which is the failure class D5.4 exists to prevent.
const DEFAULT_SAMPLE_RATE = 8000;
const DEFAULT_CHUNK_DURATION_MS = 500;
const MAX_TIMELINE_EVENTS = 100;

// Fallback only. The live value is fetched from GET /config so the server stays
// the single source of truth (DECISION.md D1.2, D5.8) — a threshold applied on
// the client but invisible to the server is a second source of truth, which is
// exactly what D1.2 removed from the verdict ladder.
//
// Measured on 800 real bonafide chunks: at 0.002 the client drops ~32% of
// ASVspoof chunks, but only 0.2% are chunks the server VAD would have scored —
// the rest is leading/trailing silence. Safe on studio audio; lower it if a
// live demo shows chunks going unsent.
const DEFAULT_SILENCE_GATE_RMS = 0.002;

// ═══════════════════════════════════════════════════════════════
// Hook
// ═══════════════════════════════════════════════════════════════

export function useDetectSynthStream() {
  const [state, setState] = useState<StreamState>({
    status: "disconnected",
    latestResponse: null,
    events: [],
    error: null,
    chunksSent: 0,
    audioLevel: 0,
    sessionPeaks: [],
    sessionAudio: null,
  });

  const wsRef = useRef<WebSocket | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  // Retained frames for the current call, and the rate they were captured at
  // (the server publishes it, so it must not be assumed at assembly time).
  const recordedRef = useRef<Int16Array[]>([]);
  const recordRateRef = useRef<number>(DEFAULT_SAMPLE_RATE);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const bufferRef = useRef<Float32Array>(new Float32Array(0));
  const animFrameRef = useRef<number>(0);

  // ─── Audio Level Monitor ────────────────────────────────────
  const monitorAudioLevel = useCallback(() => {
    if (!analyserRef.current) return;
    const data = new Uint8Array(analyserRef.current.frequencyBinCount);
    analyserRef.current.getByteTimeDomainData(data);

    let sum = 0;
    for (let i = 0; i < data.length; i++) {
      const v = (data[i] - 128) / 128;
      sum += v * v;
    }
    const rms = Math.sqrt(sum / data.length);
    const level = Math.min(1, rms * 4); // Amplify for visual

    setState((prev) => ({ ...prev, audioLevel: level }));
    // Self-referencing rAF loop: the call resolves on a LATER frame, after
    // this closure has fully initialized, so the reference is never actually
    // read before it exists — react-hooks/immutability's static check can't
    // see the deferred invocation and flags it anyway.
    // eslint-disable-next-line react-hooks/immutability
    animFrameRef.current = requestAnimationFrame(monitorAudioLevel);
  }, []);

  // ─── Start Streaming ────────────────────────────────────────
  const start = useCallback(async () => {
    try {
      setState((prev) => ({ ...prev, status: "connecting", error: null }));

      // 0. Fetch the server-authoritative silence gate. The server owns every
      // threshold (D1.2); the client must not keep an independent copy that can
      // silently drift. Failure is non-fatal — fall back to the documented
      // default rather than block capture on a config request.
      let silenceGateRms = DEFAULT_SILENCE_GATE_RMS;
      let SAMPLE_RATE = DEFAULT_SAMPLE_RATE;
      let CHUNK_DURATION_MS = DEFAULT_CHUNK_DURATION_MS;
      let CHUNK_SAMPLES = SAMPLE_RATE * (CHUNK_DURATION_MS / 1000);
      try {
        const cfgRes = await fetch(`${BACKEND_API_URL}/config`);
        if (cfgRes.ok) {
          const cfg = await cfgRes.json();
          if (typeof cfg?.client_silence_gate_rms === "number") {
            silenceGateRms = cfg.client_silence_gate_rms;
          }
          // Adopt the server's audio contract. chunk_samples is authoritative
          // (the server derives it and validates frame size against it); the
          // rate and duration are read for the AudioContext and framing.
          if (typeof cfg?.sample_rate === "number") SAMPLE_RATE = cfg.sample_rate;
          recordRateRef.current = SAMPLE_RATE;
          if (typeof cfg?.chunk_duration_ms === "number") CHUNK_DURATION_MS = cfg.chunk_duration_ms;
          CHUNK_SAMPLES =
            typeof cfg?.chunk_samples === "number"
              ? cfg.chunk_samples
              : SAMPLE_RATE * (CHUNK_DURATION_MS / 1000);
          console.info(
            `[DetectSynth] Server audio contract: ${SAMPLE_RATE} Hz, ` +
            `${CHUNK_DURATION_MS} ms, ${CHUNK_SAMPLES} samples/frame ` +
            `(${CHUNK_SAMPLES * 2} bytes).`
          );
        }
      } catch {
        console.warn(
          `[DetectSynth] Could not read /config; falling back to ` +
          `${DEFAULT_SAMPLE_RATE} Hz / gate ${DEFAULT_SILENCE_GATE_RMS}. ` +
          `If the server runs a different rate, it will reject these frames.`
        );
      }

      // 1. Get microphone access — RAW, with WebRTC processing DISABLED.
      //
      // D7.12. These three flags were all `true`, and they were destroying the
      // signal the model exists to detect. Measured on the same Sarvam clip
      // played into the same mic:
      //
      //     raw capture (QuickTime -> file)      score 0.592 - 0.636   flagged
      //     browser capture (WebRTC processing)  score 0.123           GENUINE
      //
      // noiseSuppression is built to strip non-speech spectral structure, and
      // vocoder artifacts ARE non-speech spectral structure — so it removes
      // exactly the evidence. autoGainControl renormalizes level (the model is
      // trained on rms-normalized input, so AGC fights preprocess_chunk), and
      // echoCancellation applies adaptive filtering that alters the spectrum.
      //
      // It looked like it was working: a genuine caller measured 0.158 and read
      // GENUINE. It was not working. EVERYTHING read genuine, deepfakes
      // included, because the discriminative content had been filtered out
      // before the model ever saw a sample.
      //
      // A detector must see the channel as it is. Cleaning the audio first is
      // the client-side form of the train/serve skew this project already fixed
      // once in Phase 1A.
      //
      // autoGainControl is deliberately LEFT ON, and the distinction matters:
      //
      //   noiseSuppression  alters the SPECTRUM  -> destroys the evidence
      //   echoCancellation  alters the SPECTRUM  -> adaptive filtering
      //   autoGainControl   alters LEVEL only    -> harmless here
      //
      // preprocess_chunk rms-normalizes every chunk, so a level change is
      // removed before the model sees it. Turning AGC off as well was an
      // over-correction, and it broke the system a third way: raw phone-speaker
      // capture was then too quiet for the VAD, which gated 34 of 63 chunks as
      // silence. The deepfake scored 0.5-0.82 on the chunks that survived, but
      // only 29 cleared the gate and the evidence guard needs 30 — so a
      // correctly-detected spoof still displayed GENUINE, one chunk short.
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          sampleRate: SAMPLE_RATE,
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: true,
        },
      });
      mediaStreamRef.current = stream;

      // 2. Set up AudioContext
      const audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE });
      audioContextRef.current = audioCtx;

      const source = audioCtx.createMediaStreamSource(stream);

      // Analyser for waveform visualization
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 2048;
      source.connect(analyser);
      analyserRef.current = analyser;

      // ScriptProcessor for raw PCM access
      // Note: ScriptProcessorNode is deprecated but widely supported.
      // AudioWorklet would be the modern alternative.
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      processorRef.current = processor;

      // ─── Anti-aliasing guard (DECISION.md D5.7) ────────────────
      // We ASK for an 8 kHz AudioContext above. Chrome and Firefox honour that
      // and resample the mic internally with a proper filter, in which case
      // audioCtx.sampleRate === 8000 and the loop below is a passthrough.
      //
      // But that behaviour is not guaranteed (Safari has historically ignored
      // the request). If the context runs at 44.1/48 kHz, the loop below
      // decimates by linear interpolation, which is NOT an anti-aliasing
      // filter: everything above 4 kHz folds back into the speech band. A pure
      // 6 kHz tone, measured, survives naive decimation at RMS 0.707 and
      // reappears at 2 kHz (|8000 - 6000|), versus 0.004 with proper
      // resampling — a ~170x difference.
      //
      // So band-limit in native code BEFORE decimating, but ONLY when we are
      // actually decimating. When the context is already at 8 kHz the browser
      // has filtered correctly and an extra low-pass would attenuate the
      // 3.5-4 kHz band — which measurement shows carries the MOST
      // discriminative energy (top Log-Mel rows are 59-63 of 64). Filtering
      // unconditionally would remove signal to fix a problem that isn't there.
      const needsDecimation = audioCtx.sampleRate !== SAMPLE_RATE;
      let captureTail: AudioNode = source;
      if (needsDecimation) {
        console.warn(
          `[DetectSynth] AudioContext is ${audioCtx.sampleRate} Hz, not ${SAMPLE_RATE} Hz. ` +
          `Applying an anti-aliasing low-pass before decimation.`
        );
        // Two cascaded biquads ≈ -24 dB/octave. The cutoff is DERIVED from the
        // target rate, not hardcoded: it must sit just under that rate's
        // Nyquist. A literal 3800 Hz was correct while the wire was always
        // 8 kHz (Nyquist 4000) and became actively harmful the moment score
        // fusion raised the wire to 16 kHz — it would have discarded the whole
        // 3.8-8 kHz band, which is exactly the band the 16 kHz model exists to
        // read, and done so silently because the frames stay the right size.
        const cutoffHz = (SAMPLE_RATE / 2) * 0.95;   // 3800 @ 8k, 7600 @ 16k
        for (let i = 0; i < 2; i++) {
          const lp = audioCtx.createBiquadFilter();
          lp.type = "lowpass";
          lp.frequency.value = cutoffHz;
          lp.Q.value = 0.707; // Butterworth — flat passband, no resonant peak
          captureTail.connect(lp);
          captureTail = lp;
        }
        // No ref needed: audioCtx.close() in stop() tears down the whole graph.
      }

      // 3. Connect WebSocket
      const ws = new WebSocket(BACKEND_WS_URL);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onopen = () => {
        recordedRef.current = [];
        setState((prev) => ({
          ...prev,
          status: "connected",
          chunksSent: 0,
          sessionPeaks: [],
          sessionAudio: null,
          events: [],
        }));
        monitorAudioLevel();
      };

      ws.onmessage = (event) => {
        try {
          const response: DetectSynthResponse = JSON.parse(event.data);

          const newEvent: TimelineEvent = {
            id: `${response.chunk_index}-${Date.now()}`,
            verdict: response.classification.verdict,
            score: response.classification.raw_score,
            timestamp: new Date(),
            isSpeech: response.vad.is_speech,
          };

          setState((prev) => ({
            ...prev,
            latestResponse: response,
            events: [newEvent, ...prev.events].slice(0, MAX_TIMELINE_EVENTS),
          }));
        } catch {
          // Ignore parse errors for non-JSON messages
        }
      };

      ws.onclose = () => {
        setState((prev) => ({ ...prev, status: "disconnected" }));
      };

      ws.onerror = () => {
        setState((prev) => ({
          ...prev,
          status: "disconnected",
          error: "WebSocket connection failed. Is the backend running on port 8000?",
        }));
      };

      // 4. Audio processing — accumulate samples and resample down to 8kHz
      let sampleBuffer = new Float32Array(0);

      processor.onaudioprocess = (e) => {
        const inputData = e.inputBuffer.getChannelData(0);

        // Accumulate raw hardware samples (typically 44100Hz or 48000Hz)
        const newBuffer = new Float32Array(sampleBuffer.length + inputData.length);
        newBuffer.set(sampleBuffer);
        newBuffer.set(inputData, sampleBuffer.length);
        sampleBuffer = newBuffer;

        const actualSampleRate = audioCtx.sampleRate;
        const targetChunkDurationSec = CHUNK_DURATION_MS / 1000;
        const rawSamplesNeeded = Math.round(actualSampleRate * targetChunkDurationSec);

        // Send when we have accumulated a full 500ms at the hardware sample rate
        while (sampleBuffer.length >= rawSamplesNeeded) {
          const rawChunk = sampleBuffer.slice(0, rawSamplesNeeded);
          sampleBuffer = sampleBuffer.slice(rawSamplesNeeded);

          // Linear resampling: hardware rate (e.g. 48000Hz) → target 8000Hz (yielding exactly 4000 samples)
          const chunk = new Float32Array(CHUNK_SAMPLES);
          const ratio = actualSampleRate / SAMPLE_RATE;
          for (let i = 0; i < CHUNK_SAMPLES; i++) {
            const originIndex = i * ratio;
            const idxFloor = Math.floor(originIndex);
            const idxCeil = Math.min(rawChunk.length - 1, Math.ceil(originIndex));
            const frac = originIndex - idxFloor;
            chunk[i] = rawChunk[idxFloor] * (1 - frac) + rawChunk[idxCeil] * frac;
          }

          // ─── Client-Side Silence Gate ─────────────────────
          let sumSq = 0;
          for (let i = 0; i < CHUNK_SAMPLES; i++) {
            sumSq += chunk[i] * chunk[i];
          }
          const rms = Math.sqrt(sumSq / CHUNK_SAMPLES);
          if (rms < silenceGateRms) {
            // Below the server-published silence gate — don't spend network or
            // inference budget on it. Measured: only 0.2% of chunks dropped here
            // are ones the server VAD would have scored.
            continue;
          }

          // Convert float32 [-1, 1] to int16 [-32768, 32767]
          const int16 = new Int16Array(CHUNK_SAMPLES);
          for (let i = 0; i < CHUNK_SAMPLES; i++) {
            const s = Math.max(-1, Math.min(1, chunk[i]));
            int16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
          }

          // Send binary frame if WebSocket is open
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(int16.buffer);
            // Retain the frame we just sent. ws.send() copies, so keeping this
            // reference is safe and costs no extra allocation.
            if (recordedRef.current.length < MAX_RECORD_CHUNKS) {
              recordedRef.current.push(int16);
            }
            let peak = 0;
            for (let i = 0; i < CHUNK_SAMPLES; i++) {
              const v = Math.abs(chunk[i]);
              if (v > peak) peak = v;
            }
            setState((prev) => ({
              ...prev,
              chunksSent: prev.chunksSent + 1,
              sessionPeaks:
                prev.sessionPeaks.length < MAX_RECORD_CHUNKS
                  ? [...prev.sessionPeaks, peak]
                  : prev.sessionPeaks,
            }));
          }
        }

        // Store for waveform visualization
        bufferRef.current = inputData.slice();
      };

      // Feed the processor from the END of the anti-alias chain when one was
      // inserted, otherwise straight from the source.
      captureTail.connect(processor);
      processor.connect(audioCtx.destination);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Failed to start audio capture";
      setState((prev) => ({
        ...prev,
        status: "disconnected",
        error: message,
      }));
    }
  }, [monitorAudioLevel]);

  // ─── Stop Streaming ─────────────────────────────────────────
  const stop = useCallback(() => {
    cancelAnimationFrame(animFrameRef.current);

    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current = null;
    }
    if (audioContextRef.current) {
      audioContextRef.current.close();
      audioContextRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
    }
    analyserRef.current = null;

    // Assemble the call into something playable. Done on stop rather than per
    // frame: a call is reviewed after it ends, and rebuilding the container
    // twice a second would be pure waste.
    const wav = framesToWavFile(
      recordedRef.current,
      recordRateRef.current,
      `call-${new Date().toISOString().slice(11, 19).replace(/:/g, "")}.wav`
    );

    setState((prev) => ({
      ...prev,
      status: "disconnected",
      audioLevel: 0,
      sessionAudio: wav ?? prev.sessionAudio,
    }));
  }, []);

  // ─── Cleanup on unmount ─────────────────────────────────────
  useEffect(() => {
    return () => {
      stop();
    };
  }, [stop]);

  return {
    ...state,
    start,
    stop,
    analyserRef,
  };
}
