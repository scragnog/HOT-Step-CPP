// llm/ollama.ts — Ollama (Local) provider

import { config } from '../../../config.js';
import { LLMProvider, noThinkSystemPrompt } from './base.js';
import type { ProviderInfo, ChunkCallback, CallOptions } from './types.js';
import { skipThinkingSignal } from './types.js';

type ModelUse = { base: string; model: string; active: number; dirty: boolean; eviction?: Promise<void> };
const modelUses = new Map<string, ModelUse>();
let unloading: Promise<void> | undefined;

function localOllama(base: string): boolean {
  try {
    const url = new URL(base);
    return (url.protocol === 'http:' || url.protocol === 'https:') &&
      ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname);
  } catch { return false; }
}

function modelName(name: string): string {
  return name.includes(':') ? name : `${name}:latest`;
}

/** Best effort, bounded eviction of idle models this process has used. */
export async function unloadUsedOllamaModels(): Promise<void> {
  if (unloading) return unloading;
  const candidates = [...modelUses.values()].filter(use => use.dirty && !use.active && localOllama(use.base));
  if (!candidates.length) return;
  // Reserve every candidate before yielding so a new call waits for its unload.
  let release!: () => void;
  const reserved = new Promise<void>(resolve => { release = resolve; });
  for (const use of candidates) use.eviction = reserved;
  unloading = (async () => {
    const signal = AbortSignal.timeout(3000);
    try {
      for (const use of candidates) {
        try {
        const response = await fetch(`${use.base}/api/generate`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: use.model, keep_alive: 0 }), signal,
        });
        if (response.status === 404) {
          await response.text();
          use.dirty = false;
          continue;
        }
        if (!response.ok) throw new Error(`unload returned ${response.status}`);
        await response.text();
        while (true) {
          const ps = await fetch(`${use.base}/api/ps`, { signal });
          if (!ps.ok) throw new Error(`model list returned ${ps.status}`);
          const data = await ps.json() as { models?: { name?: string; model?: string }[] };
          if (!Array.isArray(data.models)) throw new Error('invalid model list');
          if (!data.models.some(item => modelName(item.name || item.model || '') === modelName(use.model))) break;
          await new Promise<void>(resolve => setTimeout(resolve, 100));
        }
        use.dirty = false;
        } catch (err) {
          console.warn('[Ollama] Could not confirm model unload:', err instanceof Error ? err.message : err);
          if (signal.aborted) break;
        }
      }
    } finally {
      for (const use of candidates) use.eviction = undefined;
      release();
    }
  })();
  try { await unloading; } finally { unloading = undefined; }
}

export class OllamaProvider extends LLMProvider {
  id = 'ollama';
  get local() { return true; }
  name = 'Ollama (Local)';
  get defaultModel() { return config.lireek.ollamaModel; }
  
  isAvailable() { return true; }
  
  private async getLocalModels(): Promise<string[]> {
    try {
      const resp = await fetch(`${config.lireek.ollamaBaseUrl}/api/tags`, { signal: AbortSignal.timeout(3000) });
      if (!resp.ok) return [];
      const data = await resp.json();
      this.availableModels = data.models?.map((m: any) => m.name) || [];
      return this.availableModels;
    } catch { return []; }
  }

  async toInfoAsync(): Promise<ProviderInfo> {
    const models = await this.getLocalModels();
    return {
      ...this.toInfo(),
      models: models.length ? models : [this.defaultModel],
      // The model chosen on the Settings page wins whenever the server
      // is actually serving it. This used to be `models[0]`, so the
      // configured model was only ever used when the server was
      // unreachable — i.e. the setting was dead exactly when it could
      // have worked, and the picker silently defaulted to whatever the
      // server happened to list first.
      default_model: this.preferredModel(models),
    };
  }

  async call(systemPrompt: string, userPrompt: string, model?: string, onChunk?: ChunkCallback, options?: CallOptions): Promise<string> {
    const base = config.lireek.ollamaBaseUrl.replace(/\/$/, '');
    const url = `${base}/api/chat`;
    const noThink = !!options?.noThink;
    const payload: Record<string, any> = {
      model: model || this.defaultModel,
      messages: [
        { role: 'system', content: noThink ? noThinkSystemPrompt(systemPrompt) : systemPrompt },
        { role: 'user', content: userPrompt },
      ],
      stream: !!onChunk,
      options: { num_predict: 8196 }
    };
    // Native Ollama switch for thinking models (qwen3, deepseek-r1, ...).
    if (noThink) {
      payload.think = false;
      // Qwen's official non-thinking sampling profile — presence_penalty=1.5
      // is their documented guard against degenerate repetition loops.
      payload.options = {
        ...payload.options,
        temperature: options?.temperature ?? 0.7,
        top_p: options?.top_p ?? 0.8,
        top_k: 20,
        presence_penalty: 1.5,
      };
    }

    const key = JSON.stringify([base, modelName(payload.model)]);
    let use = modelUses.get(key);
    if (!use) { use = { base, model: payload.model, active: 0, dirty: false }; modelUses.set(key, use); }
    while (use.eviction) await use.eviction;
    use.active++;
    use.dirty = true;
    try {
    return await this.withCompletion(onChunk, async (fetch, onChunk) => {
      const doFetch = () => fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      let resp = await doFetch();
      // Non-thinking models reject the `think` field — retry once without it.
      if (!resp.ok && noThink && resp.status === 400 && 'think' in payload) {
        await resp.body?.cancel();
        delete payload.think;
        resp = await doFetch();
      }

      if (!resp.ok) throw new Error(`Ollama error: ${resp.status} ${await resp.text()}`);

      if (onChunk) {
        if (!resp.body) return '';
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let fullText = '';
        try {
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            const chunkLines = decoder.decode(value, { stream: true }).split('\n');
            for (const line of chunkLines) {
              if (!line.trim()) continue;
              try {
                const parsed = JSON.parse(line);
                // Display-only: stream reasoning to UI but don't keep in result
                const reasoning = parsed.message?.thinking || parsed.message?.reasoning_content;
                if (reasoning) {
                  onChunk(reasoning);
                  continue;
                }
                const content = parsed.message?.content;
                if (content) {
                  fullText += content;
                  onChunk(content);
                  if (skipThinkingSignal && fullText.includes('<think>') && !fullText.includes('</think>')) {
                    reader.cancel();
                    return fullText;
                  }
                }
              } catch (e) {}
            }
          }
        } finally { reader.releaseLock(); }
        return fullText;
      } else {
        const data = await resp.json();
        return data.message?.content || '';
      }
    });
    } finally { use.active--; }
  }
}
