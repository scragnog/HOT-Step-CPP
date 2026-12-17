// aiContinuePresetModel.ts - the AI-continue preset collections, prompt
// template and their shared server state. Split out of
// AiContinuePresetModal.tsx so that file exports components only
// (react-refresh/only-export-components).

import { hashImportValue, type AiContinuePresetBody } from '@/services/preferencesApi';
import { PresetCollection } from '@/services/presetCollection';
import { SettingDocument } from '@/services/settingDocument';
import { readJson, readString } from '@/utils/storage/storageJson';

// ── Preset types ──────────────────────────────────────────────────────────────
export interface AiPreset {
  id: string;
  label: string;
  value: string; // the direction string sent to the LLM
}

export type PresetCategory = 'style' | 'lyric';

// ── Built-in presets ──────────────────────────────────────────────────────────
export const BUILTIN_STYLE_PRESETS: AiPreset[] = [
  { id: 'bi-darker', label: '→ Darker', value: 'shift toward a darker, moodier tone' },
  { id: 'bi-brighter', label: '→ Brighter', value: 'shift toward a brighter, more uplifting feel' },
  { id: 'bi-heavier', label: '→ Heavier', value: 'make it heavier, more aggressive, more energy' },
  { id: 'bi-softer', label: '→ Softer', value: 'soften the sound, more intimate and quiet' },
  {
    id: 'bi-electronic',
    label: '→ Electronic',
    value: 'push toward electronic, synthetic textures',
  },
  { id: 'bi-organic', label: '→ Organic', value: 'push toward organic, acoustic, live-sounding' },
  { id: 'bi-stripped', label: '→ Stripped', value: 'strip it back, minimal arrangement' },
  { id: 'bi-dense', label: '→ Dense', value: 'make it denser, more layered and complex' },
  {
    id: 'bi-flip',
    label: 'Flip Genre',
    value: 'completely flip the genre to something unexpected but complementary',
  },
  {
    id: 'bi-timeskip',
    label: 'Era Shift',
    value: 'shift the sonic palette to a different era or decade',
  },
  {
    id: 'bi-mash',
    label: 'Genre Mash',
    value: 'blend two contrasting genres together in an unexpected way',
  },
  {
    id: 'bi-plottwist',
    label: 'Plot Twist',
    value: 'dramatic tonal shift — surprise the listener',
  },
];

export const BUILTIN_LYRIC_PRESETS: AiPreset[] = [
  {
    id: 'bl-chorus',
    label: '→ Chorus',
    value: 'write a chorus section that captures the emotional peak',
  },
  { id: 'bl-verse', label: '→ Verse', value: 'write the next verse, advancing the narrative' },
  {
    id: 'bl-bridge',
    label: '→ Bridge',
    value: 'write a bridge that shifts perspective or breaks the pattern',
  },
  { id: 'bl-outro', label: '→ Outro', value: 'write an outro that brings the song to a close' },
  {
    id: 'bl-darker',
    label: 'Darker theme',
    value: 'shift the lyrical theme toward something darker and more complex',
  },
  {
    id: 'bl-resolve',
    label: 'Resolve',
    value: 'resolve the tension — bring it to a satisfying conclusion',
  },
  {
    id: 'bl-escalate',
    label: 'Escalate',
    value: 'escalate the emotional intensity, raise the stakes',
  },
  {
    id: 'bl-timejump',
    label: 'Time Jump',
    value: 'jump forward in time — write from a future perspective',
  },
  { id: 'bl-pov', label: 'Flip POV', value: 'switch to the opposite point of view' },
  {
    id: 'bl-abstract',
    label: 'Abstract',
    value: 'get more abstract and metaphorical, less literal',
  },
];

// ── Default prompt template ───────────────────────────────────────────────────
export const DEFAULT_TEMPLATE = `Continue these song lyrics naturally. Keep the same voice, rhyme scheme, and emotional theme. Write only the next section (verse, chorus, or bridge as appropriate).{direction}

Existing lyrics:
{lyrics}`;

export const TEMPLATE_KEY = 'hs-ai-continue-template';
export const USER_STYLE_KEY = 'hs-ai-continue-user-style';
const USER_LYRIC_KEY = 'hs-ai-continue-user-lyric';
const PRESET_FAMILY: Record<PresetCategory, 'ai-continue-style' | 'ai-continue-lyric'> = {
  style: 'ai-continue-style',
  lyric: 'ai-continue-lyric',
};
const MIGRATED_FLAG: Record<PresetCategory, string> = {
  style: `${USER_STYLE_KEY}:server-migrated`,
  lyric: `${USER_LYRIC_KEY}:server-migrated`,
};

function loadLegacyUserPresets(key: string): AiPreset[] {
  const v = readJson<unknown>(key, []);
  return Array.isArray(v) ? v : [];
}

const legacyKey = (category: PresetCategory) =>
  category === 'style' ? USER_STYLE_KEY : USER_LYRIC_KEY;

/** Named presets live server-side (preferences, installation scope); each
 *  category is one PresetCollection, keyed by document id. The legacy
 *  browser keys are imported once and kept, but no longer written to. */
function createPresetCollection(category: PresetCategory): PresetCollection<AiContinuePresetBody> {
  return new PresetCollection<AiContinuePresetBody>({
    family: PRESET_FAMILY[category],
    migratedFlag: MIGRATED_FLAG[category],
    legacyItems: () =>
      Promise.all(
        loadLegacyUserPresets(legacyKey(category)).map(async (p) => {
          const body: AiContinuePresetBody = { label: p.label, value: p.value };
          return {
            storageKey: `${legacyKey(category)}:${p.id}`,
            sourceHash: await hashImportValue(JSON.stringify(body)),
            name: p.label,
            body,
          };
        }),
      ),
  });
}

/** The continuation prompt template (preferences.ai-continue-template).
 *  `loadTemplate` stays the synchronous first-render path for other readers
 *  (StormLiveControls.tsx); the modal keeps them in step through
 *  onTemplateChange. */
function createTemplateSetting(): SettingDocument {
  return new SettingDocument({
    family: 'ai-continue-template',
    localKey: TEMPLATE_KEY,
    fallback: DEFAULT_TEMPLATE,
    migratedFlag: `${TEMPLATE_KEY}:server-migrated`,
    read: (body) =>
      typeof body.template === 'string' && body.template ? body.template : DEFAULT_TEMPLATE,
    write: (template) => ({ template }),
  });
}

let state: {
  style: PresetCollection<AiContinuePresetBody>;
  lyric: PresetCollection<AiContinuePresetBody>;
  template: SettingDocument;
} | null = null;

/** The modal's server state, shared by every mount of it. */
export function aiContinueState() {
  return (state ??= {
    style: createPresetCollection('style'),
    lyric: createPresetCollection('lyric'),
    template: createTemplateSetting(),
  });
}

/** Test-only: start from a fresh browser state. */
export function _resetAiContinueStateForTests(): void {
  state = null;
}

export function loadTemplate(): string {
  return readString(TEMPLATE_KEY) || DEFAULT_TEMPLATE;
}
