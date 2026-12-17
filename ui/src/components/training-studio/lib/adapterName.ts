// adapterName.ts — the client-side half of the trainer's adapter-name rule.
//
// `TrainDitForm` and `TrainLmForm` each re-implemented the server's
// ADAPTER_NAME_RE. It has to agree with the route exactly: the GET path
// SANITISES the same input instead of rejecting it, so a looser client rule
// renders a green "Adapter ready" card for a directory the POST then refuses.
// One copy means the two forms cannot drift apart.

/**
 * Mirrors the server's ADAPTER_NAME_RE: 1–64 characters of `A-Z a-z 0-9 . _ -`,
 * not all dots, and not starting with one.
 */
export function isValidAdapterName(name: string): boolean {
  const trimmed = name.trim();
  return (
    /^[A-Za-z0-9._-]{1,64}$/.test(trimmed) && !/^\.+$/.test(trimmed) && !trimmed.startsWith('.')
  );
}
