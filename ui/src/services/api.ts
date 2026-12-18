// api.ts — Frontend API client
//
// Thin wrapper over the shared client (httpClient.ts → axiosClient.ts) for all
// server endpoints; each method is standalone — import only what you need.
// The bearer comes from the auth session accessor, so no function here takes
// a token.
//
// The implementation is partitioned by domain under ./api: transport helpers in
// client.ts, one module per endpoint area. This file stays the single import
// path for the app.
export * from './api/index';
