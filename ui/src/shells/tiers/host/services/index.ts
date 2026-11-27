import { defineService } from '../../app/register/services.ts';
import { registerAdapters } from './adapters.ts';
import { realGenerate } from './generate.ts';
import { registerLists } from './lists.ts';
import { registerLogs } from './logs.ts';
import { registerModels } from './models.ts';
import { registerProfiles } from './profiles.ts';
import { registerSeeds } from './seeds.ts';

registerLists();
registerModels();
registerAdapters();
registerLogs();
registerProfiles();
registerSeeds();
defineService('generate', realGenerate());
