import { createElement, useEffect } from 'react';
import { createPortal } from 'react-dom';
import { useBackends, useCapabilities, useEngineLog } from '../../../../skin-api';
import { defineService } from '../../app/register/services.ts';
import { fill } from '../../app/register/slots.ts';
import { useNotesLogs } from '../../app/store/notes-logs.ts';
import { ENGINE_IDS } from '../../definitions/engines.ts';
import type { EngineStatus } from '../../derive.ts';
import { tiersPage } from '../page.ts';

let status: EngineStatus = { up: false, engines: [] };

function LogLines() {
  const { lines } = useEngineLog();
  const dock = tiersPage().querySelector('#logs');
  if (!dock || !lines.length) return null;
  return createPortal(createElement('pre', null, lines.map(line => line.text).join('\n')), dock);
}

export function registerLogs(): void {
  defineService('logs', { status: async () => status });
  fill('overlays', LogLines);
}

export function useLogsBridge(): void {
  const { backends } = useBackends();
  const up = useCapabilities('ace')?.up;
  useEffect(() => {
    if (up === undefined && !backends.length) return;
    status = {
      up: up ?? false,
      engines: ENGINE_IDS.filter(id => backends.some(backend => backend.id === id)),
    };
    useNotesLogs.setState({ status });
  }, [backends, up]);
}
