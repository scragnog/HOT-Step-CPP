# Compare

Side-by-side listening for takes you already generated. Put two or more songs in a session, play them against one shared playhead, flip between them instantly, and score each one. Use it for seed sweeps, plugin A/B tests and checkpoint ladders, anywhere you need to hear small differences fairly.

![Compare](../../images/studio-compare-studio.webp)
<!-- screenshot: needed -->

## Where to find it

The "Compare" entry in the sidebar (`/compare`). From the Library you can also select two or more songs and press **Compare** (the button shows the count, for example Compare 3), which opens the New comparison panel with those songs already picked.

## Workflow

1. Press **New comparison**, search the library by title or style and pick songs. The first pick is the baseline. You can also pick a single song that has both Raw and post-processed (PP) audio.
2. Give it a name and, optionally, a group. A blank name uses the date and time. Sessions with the same group are listed together.
3. Press **Compare N songs** or **Compare Raw and PP**. The session opens and each Raw take is analysed in the background.
4. Press play (or Space with focus outside the controls). Tap a take or press 1 to 9 to hear Raw. If the song has a PP version, tap **PP** to hear it. Use **Set A** and **Set B** next to the sources you want, then press **A/B** or **B** to switch at the same playhead.
5. Drag across any waveform to loop a region, or use **In** and **Out** while playing. **Clear loop** removes it. A short tap on a waveform switches to that take and moves the playhead to the tapped point.
6. Turn on **Level match** to match Raw sources to the quietest measured take. PP plays at its saved level.
7. Score each take: Character and Quality from 1 to 5, a Keep switch and a Note. Any one of these marks the take scored, and a session archives itself once every take is scored.

## Controls

| Control | What it does |
|---|---|
| Show archived | Lists fully scored sessions too. |
| Unscored chips | Quick links to sessions that still need scores. The dot is green for scored, amber for partial, grey for unscored. |
| Archive / Unarchive | Icon in a session's header. Moves the session out of the default list, or back into it. |
| Delete | Icon in a session's header. Asks first, then deletes the session and its scores. |
| Seek bar | Shared playhead for all takes, with the loop region shaded. |
| A/B button | Switches between slot A and slot B at the same playhead. The button shows the take number and, for songs with two versions, Raw or PP. At the start A is the Raw baseline and B is the next Raw take, or PP in a one-song comparison. |
| Set A / Set B | Assigns that source to a slot. Choosing a source that is already in the other slot swaps the two. Selecting a source outside the pair assigns it to the other slot when you are already hearing A or B. |
| Level match | Off by default. Turns Raw sources down to the quietest measured integrated loudness and shows the gain applied. PP plays at its saved level. Compare remembers the setting. |
| Spectrum | Overlays A and B across the session width on a logarithmic 20 Hz to 20 kHz axis. **Average** samples both files and works while paused. **Live** plots both takes at the shared playhead while only the selected slot is audible. Both modes show file levels before level matching and smooth the curves in 1/12-octave bands. Compare remembers whether Spectrum is open and which mode you picked. |
| Peak hold | Adds dashed lines for the peaks from the sampled windows in Average, or since playback started in Live. |
| Take details | Under each title: baseline marker, backend, seed, and for a seed blend its second seed and blend amount. |
| Remove take (bin icon) | Asks first, then takes that song and its scores out of the session. |
| Metric chips | Integrated LUFS, short-term max, true peak (red above 0 dBTP), RMS, crest, spectral centroid, flatness, stereo correlation. |
| Difference trace | Compares the active Raw take with the Raw baseline over time, in LU for loudness and dB for log-spectral distance. |

## Tips and limits

- Score with level match on. A louder take nearly always sounds better at first.
- Analysis runs the first time a song is opened here and is cached after that; it runs again if the audio file changes.
- Removing a take or deleting a session never deletes the song from the library.
- With playback running and focus outside the controls, Tab also switches A/B.
- Pressing play here pauses the main player bar, so only one player is heard.

## Related

- [Library](library.md)
- [Generation](../generation.md)
- [Getting higher quality output](../quality.md)
