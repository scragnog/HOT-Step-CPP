// trainingApi.ts — API client for the Training Studio (Dataset phase)
//
// Talks to the Node server's /api/training endpoints. The wire types mirror
// the frozen contract in server/src/services/training/types.ts — keep both
// sides in sync by hand.

// The studio trains on this PC or on a training worker (server
// services/training/trainingWorkers.ts). API_BASE follows "Train on" and is
// for JOB CONTROL ONLY: start/cancel/status of a job running there — calls
// made through `request()`.
//
// Everything else — run records, previews, ladder review, rung/album scores,
// cleanup and finish — always reads and writes this machine's own index, via
// LOCAL_BASE / `localRequest()`, never API_BASE. A worker trains, nothing
// else: this PC's server mirrors each worker run's checkpoints and previews
// into its own folders as they land (services/training/yue2Mirror.ts), so a
// worker run is an ordinary local run here.
//
// Query reads and mutations capture their target instead of reading the
// mutable selection after scheduling: every API_BASE function takes a
// trailing `TrainingTarget` (mutations) or `TrainingReadOptions` (reads).
// `worker: undefined` keeps the current selection, `null` is this PC, a name
// is that worker. Mutations take no signal: aborting a read is fine, but a

// The implementation is partitioned by domain under ./training, one module per
// area, with `client.ts` owning the transport and the worker base rules. This
// file stays the single import path for the studio.
export * from './training';
