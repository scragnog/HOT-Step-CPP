import { useEffect } from 'react';
import { uploadRecording } from '../../../../skin-api';
import { defineService } from '../../app/register/services.ts';
import type { RecordingService } from '../../app/services/recording.ts';
import { useDesk } from '../../app/store/desk.ts';

const lengths = new Map<string, number>();
const subscribers = new Set<() => void>();

const recording: RecordingService = {
  length: file => lengths.get(file) ?? 0,
  known: () => Object.fromEntries(lengths),
  subscribe(listener) {
    subscribers.add(listener);
    return () => subscribers.delete(listener);
  },
  async upload(file) {
    const uploaded = await uploadRecording(file);
    lengths.set(uploaded.audioUrl, uploaded.length);
    subscribers.forEach(listener => listener());
    return uploaded;
  },
};

export function registerRecording(): void {
  defineService('recording', recording);
}

export function useRecordingBridge(): void {
  useEffect(() => {
    const tell = () => useDesk.getState().told({ sessions: { recording: recording.known() } });
    tell();
    return recording.subscribe(tell);
  }, []);
}
