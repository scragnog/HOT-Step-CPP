# Settings

Central configuration hub for the engine, the server, LLM providers, downloads, storage cleanup, and performance trade-offs. Reach for it to point HOT-Step at a different models folder, pick a GPU, add an API key for an external LLM provider, change the display language or theme, or clear out generated data. Most values live in the `.env` file (`settings/.env` in the data folder, or the checkout root in a development checkout without one) and this page edits it directly, with a full explanation of each key in [Configuration](../../dev/config.md).

![Settings](../../images/studio-settings.webp)
<!-- screenshot: needed -->

## Where to find it

For server diagnostics, `HOT_LOG_LEVEL` can be set in `.env` to `debug`,
`info`, `warn` or `error` before restarting. It filters selected server console
messages; engine log files and other server sources are unchanged. See
[Configuration](../../dev/config.md#logging-level).

The "Settings" entry in the sidebar, below Training. The page title shows the app version (`dev` in a source checkout).

A few related controls live outside the Settings page itself, directly in the sidebar or in the right-hand activity column:

- **Theme** (light/dark) is a sun/moon button in the sidebar, just below Settings.
- **Restart** and **Quit** are their own buttons at the bottom of the sidebar.
- The **Terminal** (engine log viewer) is a collapsible section of the right-hand activity column, alongside the Playlist / Recent Songs box and the generation Queue, present on every screen of the wide layout rather than inside Settings.
- The **VST chain** (post-processing plugin chain) opens from the global parameter bar's post-processing area, not from Settings.

See [Terminal](#terminal), [Theme, restart, and shutdown](#theme-restart-and-shutdown), and [VST chain](#vst-chain) below.

## Workflow

1. Open Settings and pick a tab: General, Environment, AI Services, Storage & Data, Performance, Updates, or Report an issue.
2. On the Environment tab, edit any field, then click **Save Environment** (or **Save Changes** on the AI Services tab, which shares the same save bar). Only changed keys are written to `.env`.
3. If a changed key needs a restart to take effect, the save bar shows which one and a **Restart now** button appears. Click it to restart the server and engine; the UI reconnects on its own once they are back.
4. General, Performance, and language/theme changes apply immediately and do not need a restart.

A small reset arrow appears beside a General or Performance setting whenever its value has moved
from the default; click it to snap that one field back. The reset persists like any other change;
it is not a page reload. The Environment and AI Services fields have no reset arrow.

Settings use a grid of cards, including paths, GPU selection, storage actions and update information. Labels and controls stay side by side when they fit inside a card; otherwise the control drops below its label. Multi-line text, the training-worker list, the Report form and status banners keep the full width. Tabs wrap so Updates and its notification dot stay visible with the sidebars open.

## Remote access

On the PC running HOT-Step, open `http://localhost:3001` to skip login.
Even on that PC, its network address counts as another device.

### Add a phone or laptop

Use a trusted home network. HOT-Step uses plain HTTP at home, so someone on
the same Wi-Fi could copy your login. To let other devices connect, set
`SERVER_HOST=0.0.0.0` in [your settings file](../../dev/config.md#ports-and-hosts)
and restart HOT-Step. Keep the port closed to the internet.

1. On the PC, open **Settings > Remote access** and click **Get a code**
   under **Add a device**.
2. On your phone, open the PC's network address, for example
   `http://192.168.1.20:3001`. Name the phone and enter the eight-digit
   code within five minutes.
3. Back on the PC, check the request's name and address. Choose **Allow**
   for your phone or **Deny** if you didn't make the request.

The phone opens HOT-Step automatically and stays logged in for 30 days.
For Docker or [RunPod](../../dev/runpod.md), use the setup key for your
first login. You can then approve other devices from that browser.

### Log out a device

In **Settings > Remote access**, find the device by name and last use and
choose **Log out**. This blocks new requests. An open stream can continue.

### Give a tool access

In **Remote access**, enter the script or app name in **Tool token name**
and click **Create tool token**. Copy it now. HOT-Step only shows it once. If copying fails over HTTP,
select the text and copy it manually. The token gives **full owner access**
for 90 days. Send it in the `X-HotStep-Token` header or set `HOTSTEP_TOKEN`
for the HOT-Step MCP server. Choose **Revoke** beside the token to stop access.

## Settings and Lyric Studio backup

The Storage & Data tab can export a versioned JSON backup of application settings and Lyric Studio data. Import validates the file, shows replacement counts, and asks before overwriting. Media files and environment settings are excluded. See [Settings and Lyric Studio backup](../settings-backup.md).

## Controls

### General tab

Under **MIDI Studio**, choose an installed or custom bank from **Preview SoundFont**. **Add SoundFont…** saves an `.sf2` or `.sf3` to the server library and selects it. The list below the picker lets you rename or remove custom banks. MIDI Studio shares this browser's selection. Settings backups and workspace archives both exclude the SoundFont library. See [MIDI Studio](midi-studio.md#preview-soundfont).

| Control | What it does |
|---|---|
| Display Language | Sets the application interface language: English, Russian, Chinese, Japanese or Korean. Applies immediately. |
| Time format | **Automatic** follows the browser locale. Choose **24-hour** or **12-hour** to override it for timestamps such as Saved covers and training runs. Logs always use 24-hour time. |
| Generic artwork | Which set of stand-in cover images a track shows until it has one of its own, Cyberpunk (the default) or Scenic; each track keeps the same image within a set. |
| "Disco Mode": Extract drum stems for visualisations | After generation, extracts kick, snare, and hi-hat stems to drive the beat-reactive visual effects (rainbow borders, snare flash, hi-hat particles). Adds roughly 60 to 90 seconds per song. |
| Measure BPM and key | Sets the default detectors for the Library dialog. Beat This! measures BPM and SheetSage2 measures key by default. Choose Essentia to measure either field on the CPU. |
| Default format / MP3 bitrate / Opus bitrate | Preferred audio format for downloads (WAV, FLAC, Opus, or MP3; FLAC by default), and the bitrate used for the two lossy formats: 128 to 320 kbps for MP3 and 96 to 256 kbps for Opus, 192 kbps by default for both. |
| Download version | Whether downloads pull the mastered version when one exists (the default), the original only, or both. |
| Include latent file | Also downloads the `.hslat` latent file alongside each track, which can be reused for covers and remixing. |
| Update adapter references | Checks Lyric Studio album presets and clears references to deleted adapter weights. Lists each changed preset and removed adapter. Existing adapters, scales, and reference tracks are kept. Runs only when clicked. |
| Use filename as trigger word | Auto-injects the adapter's filename (minus the `.safetensors` extension) into the style description at generation time. |
| Trigger word placement | Only shown when the trigger toggle above is on. Prepend, Append, or Replace, controlling where the trigger word lands relative to your style description. |

### Updates tab

The Updates tab holds build information and update checks. A small dot appears on its tab label only when an update is available. General stays in place while the status loads.

| Control | What it does |
|---|---|
| Updates | Shows the installed build, the last successful check and **Check now**. Portable installs follow Release only; source checkouts can also check Master. When supported by the Windows portable launcher, **Download update** shows the download size, progress and **Cancel**, then **Restart and install** asks for confirmation. Finish or cancel any listed jobs before retrying. A full-window screen follows the restart, reports the result and offers **Reload** to load the new UI. The last outcome, time and message remain here after reload. Older portable builds, Linux and macOS show a reason and a release link for a manual upgrade. Source checkouts tell you to close HOT-Step and run `update.bat` in the install folder. A failed check is never shown as "up to date". Startup checks only when the last success is more than a day old; **Check now** asks GitHub at most once a minute per feed. |

### Environment tab

This tab is a structured editor for `.env`, in four collapsible groups: Engine, Server, Dataset Labeling and Paths. Fields marked "Restart required" below need the app to restart before the new value takes effect; only some of them carry a "Restart" badge in the UI. The save bar's **Restart now** button (see [Workflow](#workflow)) does that without leaving the page. Every field here has a matching entry in [Configuration](../../dev/config.md), which also lists the keys this tab does not expose.

| Control | What it does |
|---|---|
| Models / Adapters directory | Where the engine looks for model and adapter files. Restart required. |
| Engine port / host | Address `ace-server` binds to. Restart required. Defaults to `8085` / `127.0.0.1`. |
| VAE chunk size / overlap | Tuning knobs for the VAE decoder's chunked decode, useful for reducing memory use on Vulkan or low-VRAM GPUs. Restart required. Defaults to `1024` / `64`. |
| GPU Device | Which GPU the engine uses. Lists detected NVIDIA cards by name and VRAM; "Auto (most VRAM)" picks the card with the most VRAM; "All GPUs" keeps every card visible to the engine, for picking one with `GGML_BACKEND` in `.env`. Restart required. Stores a stable GPU UUID rather than an index, see [Tips and limits](#tips-and-limits). Falls back to a plain text field when no GPU is detected (AMD, Intel, Apple, or CPU-only). |
| Multi-GPU workers | Experimental, off by default. Shown only when two or more NVIDIA cards are detected. Ticking cards starts one engine per ticked card instead of one engine in total. With two or more cards ticked, jobs run in parallel, one per card; training, post-processing and previews still take every card. Each model must fit in a single card's VRAM; a model is never split across cards, so a 24 GB card still cannot run something that needs 30 GB. CUDA only: Vulkan, CPU and Apple Silicon keep the single engine. Leave all unticked for the normal behaviour, where the GPU Device pick above applies. Restart required. |
| Engine workers | Read-only status, shown once more than one engine is running: worker name, card, port, ready or its status text, and "busy" while a job runs on it. With two or more workers, jobs run in parallel, one per worker. |
| Keep Models in VRAM | Passes `--keep-loaded` to the engine so the loaded models stay resident between generations instead of being reloaded each time: the DiT, adapters and VAE, and on YuE2 the composer and its adapters (CUDA and Mac Metal). A repeat job with the same models and adapter settings loads nothing; a different adapter strength, a cleared adapter or a new quantisation reloads what changed, and an explicit unload clears everything. The cost is the VRAM the loaded models hold, which depends on the model and quantisation. Off by default. Restart required. This is a different control from the "Keep DiT & VAE loaded" toggle on the Performance tab, see [Tips and limits](#tips-and-limits). |
| Server port | Port the Node server listens on. Restart required. Default `3001`. |
| Data directory | Where the SQLite database and generated assets are stored. Restart required. Empty uses `library` in the data folder; a development checkout without a data folder uses `server/data`. A relative value resolves against the data folder when there is one. |
| Training workers / Training worker tokens | List PCs as `Name=http://address:3001`, separated by commas. Match their tokens by name with `TRAINING_WORKER_TOKENS=Name=token,Name2=token`. Training worker token (singular) covers unlisted names. See [training on another PC](../training/yue2.md#training-on-another-pc). |
| Worker token (this PC as a worker) | Set only on a PC that trains for another. Use the same token on the controlling PC. It grants training and health access only. Applies live. |
| Dataset labeling throughput (Essentia / Genius / caption concurrency and intervals) | Rate limits for the background dataset-labeling queue used by Training Studio. Defaults: Essentia concurrency 2, Genius concurrency 1 with a 400 ms minimum interval, AI caption concurrency 1 with a 250 ms minimum interval. Applies live, no restart. |
| Download folder | Absolute folder that downloaded tracks are saved into, with a toast showing where each one went and an Open folder link that opens it in the file manager on the PC running HOT-Step, with the file selected on Windows and macOS. Empty (the default) keeps normal browser downloads, which also stay the route for the library's zip export. The folder is checked when you save, and an existing file is never overwritten (the new one becomes `name (2).ext`). Applies live. |
| Save songs as | How new songs and masters are stored in the library: **WAV** (the default) or **FLAC**, which takes about two thirds of the space. 16-bit renders keep every sample, and 32-bit float renders and masters are stored at 24 bits. A render that peaks above full scale stays WAV, because FLAC would clip it; this can happen to the original render of a song that also has a master. The FLAC is written last and checked against the WAV before the WAV is deleted. If anything fails, the WAV stays and the song's log says why. Songs you already have, imported tracks and stems don't change. For an MP3 or Opus copy, use Download. Applies live. |
| Lyrics export directory | Where Lyric Studio exports lyric files. Applies live. |
| MuScriptor models directory | Where MIDI Studio's transcription models live. Empty keeps the default, `models/muscriptor` under the data directory. Restart required. |

### AI Services tab

| Control | What it does |
|---|---|
| API Keys (Genius, Gemini, OpenAI, Anthropic) | Masked password fields for the access tokens external features use: Genius for lyric lookups, and the three LLM providers for anything that calls an external model. Applies live; a green save confirms the key is in use. |
| Default LLM provider | The chat provider the server uses when a request does not name one: Gemini (the default), OpenAI, Anthropic, Ollama, LM Studio, llama.cpp, Unsloth, or a generic OpenAI-compatible endpoint, listed under its display name. Training Studio's dataset captioning and labeling fall back to it, and so does the scene an LLM writes for automatic cover art. Lyric Studio and Auto-Gen have provider pickers of their own. |
| LLM call timeout (ms) | How long one call to any LLM provider may take before it is abandoned, in milliseconds. Raise it for a local model that shares the GPU with generation. Default 300000 (5 minutes); values below 10000 count as 10000. |
| Provider model overrides | One text field per provider (Gemini, OpenAI, Anthropic, Ollama, LM Studio, Unsloth, llama.cpp, OpenAI-compatible) naming which model to request. Leave blank to use the provider's built-in default. |
| Provider endpoints and credentials | For the self-hosted providers (Ollama, LM Studio, Unsloth, llama.cpp) and the generic OpenAI-compatible slot: a base URL, plus an API key, username/password, or display name where that provider needs one. Ollama and llama.cpp need only a URL; LM Studio and the OpenAI-compatible slot also take an API key; Unsloth takes a username and password, or the **Keyless local Studio** toggle for an Unsloth Studio with keyless API access turned on. Unsloth counts as unavailable, and stays out of the provider pickers, until that toggle is on or both credentials are set. |

With an Anthropic API key set, Claude model choices come from Anthropic's current model list. If that list cannot be reached, the picker shows a built-in list. The default Claude model is Haiku 4.5 unless you set `ANTHROPIC_MODEL`.

### Performance tab

| Control | What it does |
|---|---|
| Parallel Whisper Transcription | Runs lyrics transcription alongside post-processing instead of after it. CPU-only, no VRAM cost. Saves roughly 6 seconds per generation. |
| Parallel Quality Evaluation | Runs audio quality analysis alongside other pipeline stages. CPU-only. Saves roughly 2 seconds. |
| Parallel Cover Art | Starts cover art generation during post-processing instead of waiting for it to finish. Uses the GPU (Flux), so it may need VRAM headroom. Saves roughly 5 seconds. |
| Keep DiT & VAE loaded | Keeps both the DiT diffusion model and VAE decoder in VRAM at once instead of swapping them between stages. Eliminates roughly 13 seconds of load/unload per generation; uses about 8.2 GB more VRAM for an XL model. Applies per generation request, no restart. This is a different control from "Keep Models in VRAM" on the Environment tab, see [Tips and limits](#tips-and-limits). |
| Cache LM audio codes | When a generation repeats the same seed and parameters, reuses the previously computed audio codes instead of re-running the LM. Saves roughly 12 seconds on repeat generations. On by default; every other toggle on this tab starts off. |
| Generation Timeout | Time the engine can spend on a render, from 10 minutes up to 6 hours, 30 minutes by default. This applies to Create, Cover Studio, Song Builder and queued renders. Wait time in the queue does not count. When the engine renders tracks separately, each render gets its own budget. Tracks rendered together share one budget. Increase it for high step counts or slower hardware. |

### Report an issue tab

| Control | What it does |
|---|---|
| Title / What happened | Your summary and description of the problem. |
| Exact text that will be sent | A live preview of the whole report: your description, system info (app and build version, OS, GPU, compute backend, engine, model file names), the tail of the server and engine logs, and the last failed job. Home folder, user name, IP addresses, email addresses and anything that looks like a key or token are masked in the logs. Read it before you send. |
| Send to GitHub | Opens a prefilled new-issue page in your browser, tagged `in-app`. You submit it from your own GitHub account; nothing is sent from the app. The link is kept under about 7,500 characters, so the oldest log lines are dropped first and a notice says so. |
| Copy full logs | Copies the report with the full log buffers (still masked) so you can paste or attach it to the issue. |

### Storage & Data tab

The **Data folder** panel shows the active data folder and any external locations
outside it. A development checkout keeps its own folders until you schedule a change
here, and can move them to a data folder or use an existing one like a release. A
process `HOT_STEP_DATA_ROOT` override must be cleared before changing the saved location.

Choose an action, enter an absolute folder path, and click **Preview change**:

- **Move current data** transfers managed data to an empty destination. Across
  drives, the copy is verified before the source is removed.
- **Use existing folder** switches to a compatible data folder without copying,
  deleting or merging libraries.
- **Create empty data folder** starts a new library and leaves the current data
  in place.
- **Import previous install** copies data from an older app folder into the current
  empty library, preserving the previous install. Enter the old app folder rather
  than its data subfolder.

The preview shows source and destination paths, transfer size, and free-space needs
for a transfer across drives. External locations remain in place. Running or queued
generation, training and other work, or active downloads, prevent scheduling.
**Confirm and restart** saves the pending operation outside the app folder and
requests a graceful restart. Transfers run at startup before the library opens;
progress appears in the console. The saved location is reused by a fresh unzip.

If the restart request fails, the pending change stays saved. The panel offers
**Restart to apply** and **Cancel scheduled change**. Cancellation is only possible
before the transfer starts. An interrupted transfer resumes on restart; a failed
transfer shows an explanatory page. If only the saved folder is missing or inaccessible,
startup warns in the launch console and uses `HOT-Step-Data` beside the app, or the
original checkout folders in dev. This may show an empty library. The saved location
is kept; reconnect the drive and restart to use it again.

The **Workspace archive** panel exports your workspace to one zip. Enter or browse to a
destination folder and click **Check**. Switches then show each category with its size:
Library (always included), Training data, Adapters, Models (off by default) and Secrets
(off by default, because anyone holding the zip could read the keys). The panel shows the
space needed and the free space at the destination, and lists anything that stops the
export: running or queued work, a destination inside a folder being exported, or too
little space. **Start export** stays disabled while any of these remain. While the export
runs, every other change in the app is paused and the panel shows progress and a
**Cancel export** button; playback and viewing keep working. A cancelled or failed export
leaves no zip behind.

The same panel imports an archive on the machine you want to move to. Enter the zip's full
path and a new, empty data folder (outside the app folder and your current data folder),
then click **Preview import**. The preview shows when and by which version the archive was
made, size per category, free space in the new folder, and any paths the archive points at
outside itself. Those are left as they are, and ones missing on this machine are marked.
**Import and switch** unpacks into the new folder, checks every file, updates the stored
paths, then restarts HOT-Step into it. Your old data folder is not touched, so it stays as
your backup; go back with **Use existing folder** in the Data folder panel. The import
refuses to start while work is running, and an export cannot run during an import. If the
unpacking finishes while work is still running, the panel lists it and the switch waits;
cancelling then removes the new folder. After the restart the import report is saved as
`import-report.json` in the new folder. Archives only import onto the same kind of system
they came from.

| Control | What it does |
|---|---|
| Extracted Stems | Shows how many stem extractions, individual stems, and total disk space are stored, with a confirm-to-clear button that deletes all of them. |
| Nuke Generations | Permanently deletes all generated audio: songs from the library, audio files on disk, and Lyric Studio's audio-generation entries. Lyrics, profiles, and artist data are untouched. Requires a confirm click. |
| Nuke Written Lyrics | Permanently deletes all generated or written lyrics across every artist. Profiles and source lyrics are untouched. Requires a confirm click. |
| Nuke Profiles | Permanently deletes all artist profiles and the lyrics that depend on them. Source lyrics and artist data are untouched. Requires a confirm click. |

## Theme, restart, and shutdown

The theme toggle in the sidebar switches the whole app between dark and light mode immediately; the choice persists across restarts.

Restart and Quit each open a confirmation dialog before doing anything. Restart stops and relaunches the server and engine, and the UI reconnects on its own once they are back. Quit cancels every running and queued generation (the confirmation dialog is the only prompt), stops the engine and both servers, and shows a screen titled "HOT-Step CPP has shut down" with the message "You may now close this browser tab." Nothing reconnects automatically after Quit.

## Terminal

A live view of `ace-server`'s log output, with a VRAM usage badge, three stream tabs (Logs, Model Output, System) that filter the same feed by prefix, a search box that highlights matches, a pin/jump-to-bottom control for following new lines as they arrive, and a clear button. Hovering the VRAM badge lists the models resident on the GPU, each with an unload button; a model in use cannot be unloaded. It is a section of the right-hand activity column rather than part of the Settings page, see [Where to find it](#where-to-find-it). For reading it during a failed generation, see [Troubleshooting](../troubleshooting.md).

## VST chain

The post-processing VST3 chain is the **VST Chain** section inside the global parameter bar's **Post-Processing** dropdown, not part of the Settings page. **Add Plugin** opens a searchable list of installed VST3 plugins, scanned when the list opens, with a **Rescan** button. The chain lets you remove, reorder, and enable or disable plugins, launch a plugin's native GUI to edit its parameters, save and load named chain presets (stored by the server with your other presets, so every browser that opens the app sees them), and monitor live playback of the track in the player through the chain with **Monitor with VST Chain** before committing it to a render.

## Tips and limits

Two different "keep loaded" controls exist and they are not the same setting. The Environment tab's "Keep Models in VRAM" is a spawn-time engine flag (`--keep-loaded`) that needs a restart. The Performance tab's "Keep DiT & VAE loaded" is a per-request flag the UI sends with each generation and takes effect immediately. Either can be left off if VRAM is tight.

The GPU Device picker stores a GPU UUID, not the index shown next to it. `nvidia-smi` and CUDA can enumerate multiple GPUs in different orders, so an index-based pick has historically selected the wrong card on mixed-GPU machines; UUIDs remove that ambiguity. A `.env` written before this fix, or a hand-edited one, still works: the picker resolves an old index-shaped value onto the matching card and re-saves it as a UUID next time you touch the field.

Warm-on-startup, which pre-loads a configured DiT, VAE, and adapter right after the engine boots so the first generation skips the cold start, is not currently exposed on this page. It is `.env`-only and requires "Keep Models in VRAM" to be on as well; see [Configuration](../../dev/config.md).

Saving the Environment or AI Services tab only writes keys you changed; unmodified fields are left alone even if they are showing a resolved default rather than something explicitly set in `.env`.

## Related

- [Model Manager](model-manager.md)
- [Getting started](../getting-started.md)
- [Troubleshooting](../troubleshooting.md)
- [Configuration](../../dev/config.md)
- [Lyric Studio](lyric-studio.md)

For upgrade, layout and recovery instructions, see [Data folder and upgrades](../data-folder.md).
Service keys live in the data folder's `settings/.env` and the MuScriptor token in `library/muscriptor/hf_token`, so a new version that reuses the folder keeps them. The JSON export in the backup panel does not include either; see [Settings and Lyric Studio backup](../settings-backup.md).
