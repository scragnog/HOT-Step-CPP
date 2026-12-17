export interface Voice {
  src: AudioBufferSourceNode;
  gain: GainNode;
  analyser?: AnalyserNode;
}

export function stopVoiceIn(voices: Map<string, Voice>, id: string): void {
  const v = voices.get(id);
  if (!v) return;
  try {
    v.src.onended = null;
    v.src.stop();
  } catch {
    /* already stopped */
  }
  v.src.disconnect();
  voices.delete(id);
}

export function stopVoicesIn(voices: Map<string, Voice>): void {
  for (const id of [...voices.keys()]) stopVoiceIn(voices, id);
}
