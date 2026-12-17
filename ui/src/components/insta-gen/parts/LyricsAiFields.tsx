// LyricsAiFields.tsx — the Lyrics + AI fields: the subject the external LLM
// writes about, and which provider and model write it.
//
// Split out of `InstaGenPanel.tsx`. The Random button is part of the subject
// field because it is the same decision: "what is this song about".

import React from 'react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';

interface InspireProvider {
  id: string;
  name: string;
  default_model: string;
  models: string[];
}

export type LyricsAiFieldsProps = {
  subject: string;
  randomSubject: boolean;
  onSubjectChange: (value: string) => void;
  onRandomSubject: () => void;
  providers: InspireProvider[];
  currentProvider: InspireProvider | undefined;
  selectedProvider: string;
  onProviderChange: (id: string) => void;
  selectedModel: string;
  onModelChange: (model: string) => void;
};

export const LyricsAiFields: React.FC<LyricsAiFieldsProps> = (p) => (
  <>
    <div>
      <label className="block text-xs font-medium text-zinc-500 dark:text-zinc-400 mb-1.5">
        <ParamLabel
          label="Song Subject"
          info="What the song is about, in your own words. The external LLM uses this to write the lyrics for Lyrics + AI mode. Required unless Random is on, which asks the LLM to invent a subject instead of using this field."
        />
        {!p.randomSubject && <span className="text-pink-500"> *</span>}
      </label>
      <div className="flex items-stretch gap-2">
        <input
          type="text"
          value={p.subject}
          onChange={(e) => p.onSubjectChange(e.target.value)}
          placeholder={
            p.randomSubject
              ? 'Subject will be chosen at random'
              : 'e.g. a man tired from a life of working 9 to 5'
          }
          className={`flex-1 rounded-xl border bg-zinc-50 dark:bg-white/5 px-3 py-2.5 text-sm text-zinc-900 dark:text-white outline-none focus:border-pink-500/50 focus:ring-1 focus:ring-pink-500/20 transition-all ${
            p.randomSubject
              ? 'border-pink-500/30 placeholder:text-pink-400 dark:placeholder:text-pink-400/70'
              : 'border-zinc-300 dark:border-white/10 placeholder:text-zinc-400 dark:placeholder:text-zinc-500'
          }`}
        />
        <button
          onClick={p.onRandomSubject}
          disabled={!p.selectedProvider}
          className={`px-3 rounded-xl text-xs font-semibold text-white shadow-md transition-all duration-200 disabled:opacity-40 disabled:cursor-not-allowed flex items-center gap-1.5 flex-shrink-0 ${
            p.randomSubject
              ? 'bg-gradient-to-r from-pink-500 to-rose-500 shadow-pink-500/30 ring-1 ring-pink-400/50'
              : 'bg-gradient-to-r from-pink-500 to-rose-500 hover:from-pink-400 hover:to-rose-400 shadow-pink-500/20 hover:shadow-pink-500/30'
          }`}
        >
          Random
        </button>
      </div>
    </div>

    <div className="grid grid-cols-2 gap-3">
      <div>
        <label className="block text-xs font-medium text-zinc-500 dark:text-zinc-400 mb-1.5">
          <ParamLabel
            label="LLM Provider"
            info="Which configured external LLM writes the lyrics for Lyrics + AI mode. Only providers that responded successfully to a connectivity check appear here; add or fix credentials under Settings > AI Services > API Keys if none are available. Switching provider resets Model to that provider's default."
          />
        </label>
        <StyledSelect
          accent="pink"
          value={p.selectedProvider}
          onChange={p.onProviderChange}
          options={
            p.providers.length === 0
              ? [{ value: '', label: 'No providers available', disabled: true }]
              : p.providers.map((provider) => ({ value: provider.id, label: provider.name }))
          }
          className="w-full"
        />
      </div>
      <div>
        <label className="block text-xs font-medium text-zinc-500 dark:text-zinc-400 mb-1.5">
          <ParamLabel
            label="Model"
            info="Which model of the selected LLM Provider writes the lyrics. Different models vary in writing style and how closely they follow the subject; there is no single better choice, it depends on the provider and what the lyrics need."
          />
        </label>
        <StyledSelect
          accent="pink"
          value={p.selectedModel}
          onChange={p.onModelChange}
          options={(p.currentProvider?.models || []).map((model) => ({
            value: model,
            label: model,
          }))}
          className="w-full"
        />
      </div>
    </div>
  </>
);
