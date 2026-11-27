// Workflows, revisions, drafts and storage (package 7): what it draws in the shell, each in its own slot. The records
// and their steps are store/workflows.ts; the view is src/app/workflows/.

import { fill } from '../register/slots.ts';
import { ownEnter } from '../register/keys.ts';
import { WorkflowList } from '../workflows/List.tsx';
import { HeadButtons, SaveRow } from '../workflows/SaveRow.tsx';
import { DraftsButton } from '../workflows/Drafts.tsx';
import { SaveState, StoreToasts } from '../workflows/Storage.tsx';
import { service } from '../register/services.ts';
import { ServerProfiles, ServerProfileSave } from '../workflows/ServerProfiles.tsx';
import { LegacyRecords } from '../workflows/LegacyRecords.tsx';

const profiles = service('profiles');
if (profiles.kind === 'server') {
  fill('panel.workflows.head', ServerProfileSave);
  fill('panel.workflows', () => <ServerProfiles service={profiles} />);
  fill('centre.saveState', LegacyRecords);
} else {
  fill('panel.workflows.head', HeadButtons);
  fill('panel.workflows.save', SaveRow);
}
fill('panel.workflows', WorkflowList);
fill('centre.drafts', DraftsButton);
fill('centre.saveState', SaveState);
/* storage's toasts ride with the read-out, which is always drawn */
fill('centre.saveState', StoreToasts);
/* the save row's name, a row being renamed and the draft's name take their own Enter, Ctrl+Enter too (RC-09) */
ownEnter('#saveName'); ownEnter('.pren'); ownEnter('#draftName'); ownEnter('.server-record-form input');
