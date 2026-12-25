const leadSheetEngines = new Set(['yue2', 'heartmula', 'flash']);

export function coverRefusal(active: string, body: { backendId?: string; fields: Record<string, unknown> }): '' | 'engine' | 'musicxml' {
  if ((active === 'heartmula' || active === 'flash') && body.fields['cover-studio-sourceMode'] === 'musicxml') return 'musicxml';
  if (!body.backendId || body.backendId === active || (leadSheetEngines.has(active) && leadSheetEngines.has(body.backendId))) return '';
  return 'engine';
}
