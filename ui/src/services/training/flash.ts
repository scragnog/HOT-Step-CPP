// flash.ts — Flash LM LoRA API (contracts/flashTraining.ts).
//
// Flash trains on this PC only: the status, ladder and review routes are local,
// and a job start follows "Train on" like every other target's.
import type {
  FlashLadderPreview,
  FlashLadderResponse,
  FlashPrepareRequest,
  FlashStatusResponse,
  FlashTrainRequest,
  FlashTrainStarted,
} from '../../../../server/src/contracts/flashTraining';
import { jsonBody, localRequest, request, type ReadOptions, type TrainingTarget } from './client';

export function getFlashStatus(id: string, opts?: ReadOptions): Promise<FlashStatusResponse> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/flash`, undefined, opts);
}

export function startFlashPrepare(
  id: string,
  opts: FlashPrepareRequest = {},
  target?: TrainingTarget,
): Promise<{ jobId: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/flash-prepare`,
    { method: 'POST', ...jsonBody(opts) },
    target,
  );
}

export function startFlashTraining(
  id: string,
  opts: FlashTrainRequest,
  target?: TrainingTarget,
): Promise<FlashTrainStarted> {
  return request(
    `/datasets/${encodeURIComponent(id)}/flash-train`,
    { method: 'POST', ...jsonBody(opts) },
    target,
  );
}

/** A Flash run's rungs, takes, scores, blind letters and loss: GET /datasets/:id/flash-previews?run=. */
export function getFlashLadder(
  id: string,
  run: string,
  reqOpts?: ReadOptions,
): Promise<FlashLadderResponse> {
  return localRequest(
    `/datasets/${encodeURIComponent(id)}/flash-previews?run=${encodeURIComponent(run)}`,
    undefined,
    reqOpts,
  );
}

/** One more take of a saved step (0 = the base model). Silent: the ladder shows the error. */
export function renderFlashLadderTake(
  id: string,
  run: string,
  step: number,
): Promise<{ previews: FlashLadderPreview[] }> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/flash-previews/render`, {
    method: 'POST',
    ...jsonBody({ run, step }),
    timeout: 0,
    silent: true,
  });
}

export function deleteFlashRun(id: string, run: string): Promise<{ run: string; unlinked: string[] }> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/flash-runs/${encodeURIComponent(run)}`, {
    method: 'DELETE',
    silent: true,
  });
}

export function setFlashReviewComplete(
  id: string,
  run: string,
  complete: boolean,
): Promise<{ reviewComplete: boolean }> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/flash-review-complete`, {
    method: 'POST',
    ...jsonBody({ run, complete }),
    silent: true,
  });
}
