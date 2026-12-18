// data.ts — the fake library the two layout mocks draw: covers, songs, artist
// names, genres, nav groups and the send-to menu. Values only, so both shells
// and every block read the same rows.

import {
  AudioLines,
  Disc3,
  Layers,
  Library,
  Mic2,
  Music,
  Radio,
  Scissors,
  Wand2,
  GitCompare,
  Hammer,
  Piano,
  Settings as SettingsIcon,
} from 'lucide-react';

import { formatClock } from '@/utils/format/format';


export const COVERS = [
  'linear-gradient(135deg, #5b8def, #1b2a5c)',
  'linear-gradient(135deg, #e0668f, #5c1b3a)',
  'linear-gradient(135deg, #6fd3a0, #1b5c3f)',
  'linear-gradient(135deg, #c98bf0, #3f1b5c)',
  'linear-gradient(135deg, #f0b36b, #5c3a1b)',
];
export interface Song {
  id: number;
  title: string;
  meta: string;
  duration: string;
}
export const SONGS: Song[] = [
  {
    id: 1,
    title: 'Studio sketch 01',
    meta: 'Lo-fi hip hop, mellow electric piano',
    duration: '2:51',
  },
  { id: 2, title: 'Evening texture', meta: 'Ambient, warm pads, slow', duration: '3:56' },
  { id: 3, title: 'Untitled take', meta: 'Folk rock, acoustic guitar', duration: '3:03' },
  { id: 4, title: 'Ambient fragment', meta: 'Drone, field recording', duration: '0:28' },
  { id: 5, title: 'Field recording', meta: 'Spoken word, room tone', duration: '5:00' },
  { id: 6, title: 'Late bus', meta: 'Synth-pop, driving bass', duration: '3:41' },
];
// Invented names, 360 in the real picker; enough here to need a search box.
export const ARTISTS = [
  'Alder Voss',
  'Bryony Hale',
  'Calder Finch',
  'Dara Quill',
  'Elio Marsh',
  'Fenna Roake',
  'Gideon Pryce',
  'Hollis Wren',
  'Isla Thorne',
  'Jory Blaine',
  'Kestrel Moon',
  'Lenka Ashby',
];
export const GENRES = ['Lo-fi', 'Ambient', 'Folk', 'Synth-pop', 'Jazz', 'Post-rock', 'House', 'Soul'];

export const NAV_GROUPS = [
  {
    label: 'Make',
    items: [
      { id: 'create', label: 'Create', icon: Wand2 },
      { id: 'lyrics', label: 'Lyric Studio', icon: Mic2 },
      { id: 'builder', label: 'Song Builder', icon: Hammer },
      { id: 'storm', label: 'STORM', icon: Radio },
    ],
  },
  {
    label: 'Edit',
    items: [
      { id: 'cover', label: 'Cover', icon: Disc3 },
      { id: 'repaint', label: 'Repaint', icon: Scissors },
      { id: 'stems', label: 'Stems', icon: AudioLines },
      { id: 'layers', label: 'Layers', icon: Layers },
      { id: 'midi', label: 'MIDI', icon: Piano },
    ],
  },
  {
    label: 'Review',
    items: [
      { id: 'library', label: 'Library', icon: Library },
      { id: 'compare', label: 'Compare', icon: GitCompare },
    ],
  },
  { label: 'Train', items: [{ id: 'training', label: 'Training', icon: Music }] },
];
export const ALL_NAV = [
  ...NAV_GROUPS.flatMap((g) => g.items),
  { id: 'settings', label: 'Settings', icon: SettingsIcon },
];
export const SEND_TO = [
  { id: 'cover', label: 'Cover' },
  { id: 'repaint', label: 'Repaint' },
  { id: 'stems', label: 'Stems' },
  { id: 'layers', label: 'Layers' },
  { id: 'midi', label: 'MIDI' },
];
export const dur = (s: number) => formatClock(s);
