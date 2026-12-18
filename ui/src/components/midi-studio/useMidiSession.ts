// useMidiSession.ts — everything MidiPlayer needs that is not the canvas:
// the notes (live SSE or notes.json), the WebAudio synth, transport state and
// the per-family mixer.
//
// MidiPlayer keeps the piano roll and its layout; this hook owns the session
// so the component reads as a view. The split also lets the canvas pass
// (midiRoll.ts + useMidiRoll) stay independent of where the notes came from.

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { midiNotesOptions, midiJobsOptions } from '@/queries/studios/midi';
import { queryManager } from '@/queries/invalidation';
import {
  getMidiStreamUrl,
  channelLabel,
  type MidiChannelInfo,
} from '@/services/midiStudioApi';
import { MidiSynth, type PlayNote } from './midiSynth';
import { PROVISIONAL } from './midiRoll';
import { parseJson } from '@/utils/json';

export const trackKey = (ch: MidiChannelInfo) =>
  ch.isDrums ? 'drums' : 'track-' + (ch.sourceProgram ?? ch.program);

type MidiStreamEvent =
  | { type: 'provisional'; pitch: number; time: number; end: number; velocity?: number }
  | { type: 'note_start'; index: number; pitch: number; time: number; instrument: string; velocity?: number }
  | { type: 'note_end'; index: number; time: number }
  | { type: 'progress'; completed: number; total: number; phase?: string; sub?: number; seconds?: number }
  | { type: 'status' };

export interface MidiSessionOptions {
  jobId: string;
  sourceAudioUrl?: string;
  live: boolean;
}

export function useMidiSession({ jobId, sourceAudioUrl, live }: MidiSessionOptions) {
  const client = useQueryClient();
  const notesQuery = useQuery({ ...midiNotesOptions(jobId), enabled: !live });
  const parsed = live ? undefined : notesQuery.data;

  // NOTE: parent must mount the consumer with a key unique per job. Live notes
  // accumulate; when live turns false the finished notes (notes.json) replace
  // them in place, so playback carries on.
  const notesRef = useRef<PlayNote[]>([]);
  const [liveNoteCount, setNoteCount] = useState(0);
  const [redraw, setRedraw] = useState(0); // bump from event handlers
  const [isPlaying, setIsPlaying] = useState(false);
  const [crossfade, setCrossfade] = useState(50);
  const [audioDuration, setAudioDuration] = useState(0);
  const [curTime, setCurTime] = useState(0);
  const [liveFrontier, setFrontier] = useState<number | null>(live ? 0 : null);
  const [chunks, setChunks] = useState<{
    done: number;
    total: number;
    phase?: string;
    sub?: number;
  } | null>(null);
  const [liveDone, setLiveDone] = useState(!live);
  const [liveFamilies, setFamilies] = useState<string[]>([]);
  const [muted, setMuted] = useState<Set<string>>(new Set());
  const [soloed, setSoloed] = useState<Set<string>>(new Set());

  const families = useMemo(
    () => (parsed ? parsed.channels.map(trackKey) : liveFamilies),
    [parsed, liveFamilies],
  );
  const noteCount = parsed?.noteCount ?? liveNoteCount;
  const duration = Math.max(audioDuration, parsed?.durationSec ?? 0);
  const frontier = live ? liveFrontier : null;

  const audioRef = useRef<HTMLAudioElement>(null);
  const synthRef = useRef<MidiSynth | null>(null);

  // family audible = no solos active ? not muted : soloed
  const applyMixer = useCallback(
    (synth: MidiSynth, fams: string[], mutedS: Set<string>, soloS: Set<string>) => {
      for (const f of fams) {
        synth.setFamilyAudible(f, soloS.size > 0 ? soloS.has(f) : !mutedS.has(f));
      }
    },
    [],
  );

  const getSynth = useCallback((): MidiSynth => {
    if (!synthRef.current) {
      const synth = new MidiSynth();
      // seed with everything that streamed in before first play — the synth
      // is created lazily on the first user gesture, so notes accumulated in
      // notesRef must be handed over here (this was the "MIDI side silent" bug)
      synth.setAllNotes(notesRef.current);
      synthRef.current = synth;
    }
    return synthRef.current;
  }, []);

  // keep the synth's family buses in sync with mute/solo state
  useEffect(() => {
    if (synthRef.current) applyMixer(synthRef.current, families, muted, soloed);
  }, [families, muted, soloed, applyMixer]);

  const addNotes = useCallback((ns: PlayNote[]) => {
    if (!ns.length) return;
    notesRef.current.push(...ns);
    synthRef.current?.addNotes(ns);
    setFamilies((prev) => {
      const s = new Set(prev);
      let changed = false;
      for (const n of ns)
        if (!s.has(n.family)) {
          s.add(n.family);
          changed = true;
        }
      return changed ? [...s] : prev;
    });
    setNoteCount(notesRef.current.length);
  }, []);

  // the final tracks have started to arrive: the provisional ones go, playback carries on
  const dropProvisional = useCallback(() => {
    notesRef.current = notesRef.current.filter((n) => n.family !== PROVISIONAL);
    synthRef.current?.setAllNotes(notesRef.current);
    setFamilies((prev) => prev.filter((f) => f !== PROVISIONAL));
    setNoteCount(notesRef.current.length);
    setRedraw((r) => r + 1);
  }, []);

  // ── data source: SSE (live) or notes.json (finished) ──
  useEffect(() => {
    if (live) {
      const open = new Map<
        number,
        { pitch: number; time: number; instrument: string; velocity?: number }
      >();
      const es = new EventSource(getMidiStreamUrl(jobId));
      const batch: PlayNote[] = [];
      let provisional = false;
      const flush = () => {
        if (batch.length) {
          addNotes(batch.splice(0));
        }
      };
      const flushTimer = window.setInterval(flush, 200);
      es.onmessage = (msg) => {
        const ev = parseJson<MidiStreamEvent | null>(msg.data, null);
        if (!ev) return;
        {
          if (ev.type === 'provisional') {
            provisional = true;
            batch.push({
              pitch: ev.pitch,
              start: ev.time,
              duration: Math.max(0.03, ev.end - ev.time),
              family: PROVISIONAL,
              velocity: ev.velocity,
            });
          } else if (ev.type === 'note_start') {
            if (provisional) {
              flush();
              dropProvisional();
              provisional = false;
            }
            open.set(ev.index, {
              pitch: ev.pitch,
              time: ev.time,
              instrument: ev.instrument,
              velocity: ev.velocity,
            });
          } else if (ev.type === 'note_end') {
            const st = open.get(ev.index);
            if (st) {
              open.delete(ev.index);
              batch.push({
                pitch: st.pitch,
                start: st.time,
                duration: Math.max(0.03, ev.time - st.time),
                family: st.instrument,
                velocity: st.velocity,
              });
            }
          } else if (ev.type === 'progress') {
            setChunks({ done: ev.completed, total: ev.total, phase: ev.phase, sub: ev.sub });
            // dettato reports audio seconds; MuScriptor's chunks are 5 s each
            setFrontier(typeof ev.seconds === 'number' ? ev.seconds : ev.completed * 5.0);
          } else if (ev.type === 'status') {
            void queryManager.invalidate(client, midiJobsOptions().queryKey);
            void queryManager.invalidate(client, midiNotesOptions(jobId).queryKey);
            flush();
            setLiveDone(true);
            setFrontier(null);
            es.close();
          }
        }
      };
      es.onopen = () => {
        void queryManager.invalidate(client, midiJobsOptions().queryKey);
      };
      es.onerror = () => {
        void queryManager.invalidate(client, midiJobsOptions().queryKey);
      };
      return () => {
        window.clearInterval(flushTimer);
        es.close();
      };
    }
    return undefined;
  }, [jobId, live, addNotes, dropProvisional, client]);

  // ── adopt notes.json ──
  useEffect(() => {
    if (!parsed) return;
    const channels = new Map(parsed.channels.map((ch) => [ch.channel, ch]));
    const notes = parsed.notes.map((n) => {
      const ch = channels.get(n.channel);
      return {
        pitch: n.pitch,
        start: n.start,
        duration: n.duration,
        velocity: n.velocity,
        program: ch?.program,
        voice: ch && channelLabel(ch),
        family: ch ? trackKey(ch) : `ch${n.channel}`,
      };
    });
    notesRef.current = notes;
    synthRef.current?.setAllNotes(notes);
  }, [parsed]);

  // ── audio element wiring (original track = master clock) ──
  useEffect(() => {
    const el = audioRef.current;
    if (!el || !sourceAudioUrl) return;
    const onMeta = () => setAudioDuration(el.duration || 0);
    const onEnd = () => setIsPlaying(false);
    el.addEventListener('loadedmetadata', onMeta);
    el.addEventListener('ended', onEnd);
    return () => {
      el.removeEventListener('loadedmetadata', onMeta);
      el.removeEventListener('ended', onEnd);
    };
  }, [sourceAudioUrl]);

  useEffect(() => () => {
    synthRef.current?.dispose();
    synthRef.current = null;
  }, []);

  const togglePlay = useCallback(async () => {
    const el = audioRef.current;
    if (!el || !sourceAudioUrl) return;
    const synth = getSynth();
    synth.attachAudio(el);
    synth.setCrossfade(crossfade / 100);
    applyMixer(synth, families, muted, soloed);
    if (synth.playing) {
      synth.pause();
      setIsPlaying(false);
    } else {
      await synth.play();
      setIsPlaying(true);
    }
  }, [sourceAudioUrl, crossfade, getSynth, applyMixer, families, muted, soloed]);

  const toggleMute = useCallback((f: string) => {
    setMuted((prev) => {
      const s = new Set(prev);
      if (s.has(f)) s.delete(f);
      else s.add(f);
      return s;
    });
  }, []);

  const toggleSolo = useCallback((f: string) => {
    setSoloed((prev) => {
      const s = new Set(prev);
      if (s.has(f)) s.delete(f);
      else s.add(f);
      return s;
    });
  }, []);

  const handleCrossfade = useCallback((v: number) => {
    setCrossfade(v);
    synthRef.current?.setCrossfade(v / 100);
  }, []);

  const seekTo = useCallback((time: number) => {
    const el = audioRef.current;
    if (!el) return;
    if (synthRef.current) synthRef.current.seek(time);
    else el.currentTime = time;
    setCurTime(time);
    setRedraw((r) => r + 1);
  }, []);

  return {
    notesQuery,
    parsed,
    notes: notesRef,
    families,
    noteCount,
    duration,
    frontier,
    chunks,
    liveDone,
    isPlaying,
    crossfade,
    curTime,
    setCurTime,
    redraw,
    muted,
    soloed,
    audioRef,
    synthRef,
    togglePlay,
    toggleMute,
    toggleSolo,
    setCrossfade: handleCrossfade,
    seekTo,
  };
}
