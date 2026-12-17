// typeContracts.check.ts — compile-time contracts for the query layer.
//
// There is no vitest/`expectTypeOf` in this repo, so the assertions are plain
// types checked by `tsc -b`: a factory that widens its key, changes its first
// slot or drops the scope fails the build exactly as a wrong value would. The
// file is not named `*.test.ts` on purpose — `node --test` must not execute it.
//
// Adding a factory: assert its key is a ServerKey and pin the one slot that
// distinguishes it. `@ts-expect-error` lines must keep failing; if a widening
// makes one compile, tsc reports the unused suppression.

import type { Filters, ServerKey } from '@/queries/keys';
import { sharedKeys } from '@/queries/keys';
import { songsOptions } from '@/queries/shell-queue/songs';
import { recordingsOptions } from '@/queries/studios/recordings';

type Equal<A, B> =
  (<T>() => T extends A ? 1 : 2) extends <T>() => T extends B ? 1 : 2 ? true : false;
type Expect<T extends true> = T;
type Extends<A, B> = A extends B ? true : false;

/** Every read key is the canonical five-slot tuple, not a widened array. The
 *  factory's key carries TanStack's data tag, so it is assignable to ServerKey
 *  rather than equal to it; the slots are what callers rely on. */
export type SongsKeyIsServerKey = Expect<
  Extends<ReturnType<typeof songsOptions>['queryKey'], ServerKey>
>;
export type RecordingsKeyIsServerKey = Expect<
  Extends<ReturnType<typeof recordingsOptions>['queryKey'], ServerKey>
>;
export type SongsKeyHasFiveSlots = Expect<
  Equal<ReturnType<typeof songsOptions>['queryKey']['length'], 5>
>;
export type RecordingsKeyHasFiveSlots = Expect<
  Equal<ReturnType<typeof recordingsOptions>['queryKey']['length'], 5>
>;

/** The slots that identify the resource survive the factory. The resource slot
 *  is the Resource union by design (a factory key is not narrowed to one
 *  literal after queryOptions); the marker and the id/filter slots are what
 *  callers pass around and what must not drift. */
export type SharedKeyMarker = Expect<Equal<ReturnType<typeof sharedKeys.songs>[0], 'hs'>>;
export type SongsMarker = Expect<Equal<ReturnType<typeof songsOptions>['queryKey'][0], 'hs'>>;
export type SongsIdSlot = Expect<
  Equal<ReturnType<typeof songsOptions>['queryKey'][3], string | number | null>
>;
export type RecordingsIdSlot = Expect<
  Equal<ReturnType<typeof recordingsOptions>['queryKey'][3], string | number | null>
>;
export type SongsFilterSlot = Expect<
  Equal<ReturnType<typeof songsOptions>['queryKey'][4], Filters>
>;

/** A key is never assignable to a string: a caller cannot accidentally log or
 *  compare against the wrong thing without the compiler noticing. */
// @ts-expect-error a query key is a tuple, never a bare string
export const keyIsNotAString: string = sharedKeys.songs();
