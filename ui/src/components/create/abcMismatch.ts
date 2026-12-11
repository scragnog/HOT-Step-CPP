import { keyOption } from '../../utils/abc/keyScale';

/** Read only the opening header, not later key or tempo changes. */
export function abcMismatch(abc: string, key: string, bpm: number) {
  const header = abc.split(/^\s*K:/m, 2);
  const keyMatch = /^\s*K:\s*([A-Ga-g])([#b♯♭]?)(maj(?:or)?|m(?:in(?:or)?)?)?(?:\s|%|$)/im.exec(abc);
  const scoreKey = keyMatch ? keyOption(`${keyMatch[1].toUpperCase()}${keyMatch[2]} ${keyMatch[3]?.toLowerCase().startsWith('m') && !keyMatch[3].toLowerCase().startsWith('maj') ? 'minor' : 'major'}`) : '';
  const q = /^\s*Q:\s*(?:(\d+)\s*\/\s*(\d+)\s*=\s*)?(\d+(?:\.\d+)?)\s*(?:%.*)?$/m.exec(header[0]);
  const tempo = q ? Number(q[3]) * (q[1] ? Number(q[1]) / Number(q[2]) * 4 : 1) : 0;
  const scoreBpm = Number.isInteger(tempo) && tempo > 0 && tempo <= 240 ? tempo : 0;
  const validKey = scoreKey && /^[A-G](?:#)? (?:major|minor)$/.test(scoreKey) ? scoreKey : '';
  return { scoreKey: validKey, scoreBpm, keyDiffers: !!validKey && !!key && keyOption(key) !== validKey, bpmDiffers: !!scoreBpm && bpm > 0 && bpm !== scoreBpm };
}
