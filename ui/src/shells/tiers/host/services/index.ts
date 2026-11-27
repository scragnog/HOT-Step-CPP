// The services the page runs on: the real ones as they land (S3 generate; S4 the catalogues), the simulated server's
// for the rest. services/mock/index.ts registers all nine at once, so the shell registers them one by one instead.

import { defineService } from '../../app/register/services.ts';
import { mockAdapters } from '../../app/services/mock/adapters.ts';
import { buildSession } from '../../app/services/mock/build.ts';
import { mockLists } from '../../app/services/mock/lists.ts';
import { mockLogs } from '../../app/services/mock/logs.ts';
import { mockModels } from '../../app/services/mock/models.ts';
import { recordings } from '../../app/services/mock/recording.ts';
import { references } from '../../app/services/mock/references.ts';
import { mockScore } from '../../app/services/mock/score.ts';
import { realGenerate } from './generate.ts';

defineService('lists', mockLists());
defineService('models', mockModels());
defineService('adapters', mockAdapters());
defineService('references', references);
defineService('logs', mockLogs());
defineService('recording', recordings);
defineService('score', mockScore());
defineService('build', buildSession);
defineService('generate', realGenerate());
