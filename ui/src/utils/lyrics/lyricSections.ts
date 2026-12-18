/** Splits lyrics at `[Tag]` lines so one section can be edited or replaced on its own. */

export interface LyricSection {
  /** Offsets into the source text; `text.slice(start, end)` is the whole section. */
  start: number;
  end: number;
  /** The `[Tag]` line without its newline, or '' for text before the first tag. */
  tag: string;
  /** Lines after the tag, without the newline that follows it. */
  body: string;
}

const TAG_LINE = /^\[[^\]\n]+\][ \t]*$/;

export function splitSections(text: string): LyricSection[] {
  const starts: number[] = [];
  let pos = 0;
  for (const line of text.split('\n')) {
    if (TAG_LINE.test(line.replace(/\r$/, ''))) starts.push(pos);
    pos += line.length + 1;
  }
  if (!starts.length) return [{ start: 0, end: text.length, tag: '', body: text }];
  const first = starts[0];
  if (first !== undefined && first > 0) starts.unshift(0);
  return starts.map((start, i) => {
    const end = starts[i + 1] ?? text.length;
    const chunk = text.slice(start, end);
    const nl = chunk.indexOf('\n');
    const head = nl < 0 ? chunk : chunk.slice(0, nl);
    const isTag = TAG_LINE.test(head.replace(/\r$/, ''));
    return {
      start,
      end,
      tag: isTag ? head.replace(/\r$/, '') : '',
      body: isTag ? (nl < 0 ? '' : chunk.slice(nl + 1)) : chunk,
    };
  });
}

/** Replace one section's tag and body; every other byte of `text` is untouched.
 *  The section's trailing blank lines are kept, so the gap to the next section survives. */
export function replaceSection(
  text: string,
  index: number,
  next: { tag: string; body: string },
): string {
  const section = splitSections(text)[index];
  if (!section) return text;
  const trail = /\n*$/.exec(text.slice(section.start, section.end))![0];
  const body = next.body.replace(/\n+$/, '');
  const chunk = (next.tag ? next.tag + (body ? '\n' : '') : '') + body;
  return (
    text.slice(0, section.start) +
    chunk +
    (section.end === text.length && !trail ? '' : trail || '\n') +
    text.slice(section.end)
  );
}
