// sseFrames.ts — the one Server-Sent-Events frame reader.
//
// Three clients read an SSE body and each split it by hand: apiClient's
// streamEvents, workflowApi's followJob and assistantApi's chatStream. (A
// fourth, the curated-profile modal, did too until its build began answering
// once.) They agreed on the split and disagreed on the details — the first three read only the first `data:` line of a frame, none
// of them cancelled the body when a handler threw, and two carried an event
// name into the next frame. This is the reader they share instead.

/** One frame: its `data:` payloads joined by a newline, and the `event:` name
 *  that framed it ('' when the server sent none). The name belongs to its own
 *  frame, so a `data:` after `event: complete` is unnamed again. */
export interface SseFrame {
  event: string;
  data: string;
}

/**
 * Read `body` to its end, handing each frame to `onFrame`. Resolves when the
 * server ends the stream.
 *
 * A throwing `onFrame` (or a read error) must not leave the body locked and
 * the connection open: `cancel()` first — it closes the underlying stream and
 * is a no-op if it already ended on its own — then release the lock, so a
 * caller that wraps the body elsewhere isn't stuck behind this reader.
 */
export async function readSseFrames(
  body: ReadableStream<Uint8Array>,
  onFrame: (frame: SseFrame) => void,
): Promise<void> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      // CRLF is legal and may straddle two chunks, so the buffer is normalized
      // after the append rather than each chunk on its own. A frame's payload
      // is whatever its `data:` lines hold — a JSON body the server wrapped at
      // 80 columns arrives in three.
      buffer = (buffer + decoder.decode(value, { stream: true })).replace(/\r\n/g, '\n');
      let at;
      while ((at = buffer.indexOf('\n\n')) >= 0) {
        const block = buffer.slice(0, at);
        buffer = buffer.slice(at + 2);
        let event = '';
        const data: string[] = [];
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) event = line.slice(6).trim();
          else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
        }
        // A block of comments or ids alone is not a dispatch.
        if (event || data.length) onFrame({ event, data: data.join('\n') });
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
