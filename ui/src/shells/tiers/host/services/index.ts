// The services the page runs on: the real ones as they land (generate; models, lists, adapters and logs), the simulated server's
// for the rest. services/mock/index.ts registers all nine at once, so the shell registers them one by one instead.

import { defineService } from '../../app/register/services.ts';
import { buildSession } from '../../app/services/mock/build.ts';
import { recordings } from '../../app/services/mock/recording.ts';
import { references } from '../../app/services/mock/references.ts';
import { mockScore } from '../../app/services/mock/score.ts';
import { registerAdapters } from './adapters.ts';
import { realGenerate } from './generate.ts';
import { registerLists } from './lists.ts';
import { registerLogs } from './logs.ts';
import { registerModels } from './models.ts';

registerLists();
registerModels();
registerAdapters();
defineService('references', references);
registerLogs();
defineService('recording', recordings);
defineService('score', mockScore());
defineService('build', buildSession);
defineService('generate', realGenerate());
