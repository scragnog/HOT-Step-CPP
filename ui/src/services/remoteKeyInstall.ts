// remoteKeyInstall.ts - installs the remote-key fetch wrapper as an import side effect.
//
// main.tsx imports this FIRST. Imports evaluate before main.tsx's own body runs, and some stores call fetch()
// while they are evaluated (globalParamsStore mirrors the active models at boot). A wrapper installed from
// main.tsx's body is too late for those: the request goes out without the key and a keyed server answers 401.

import { installRemoteKey } from './remoteKey';

installRemoteKey();
