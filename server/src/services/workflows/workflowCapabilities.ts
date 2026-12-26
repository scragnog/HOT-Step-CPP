import { getBackend } from '../backends/registry.js';
import { WorkflowError } from './workflowJobs.js';

// The audio queue switches engines when the job reaches the front.
export async function workflowCapabilities(id: string) {
  const backend = getBackend(id);
  if (!backend) throw new WorkflowError(400, 'Unknown backend');
  return backend.capabilities();
}
