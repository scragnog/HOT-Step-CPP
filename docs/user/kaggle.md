# Running on Kaggle

[`kaggle/HOT-Step.ipynb`](../../kaggle/HOT-Step.ipynb) runs the Linux release on a
Kaggle GPU and saves renders for download. It runs without a web UI.

## Workflow

1. Import the notebook into Kaggle. In session settings, turn **Internet** on and
   select a **T4** or **P100** GPU. Availability and Internet access depend on
   your account and session. HOT-Step uses one GPU even in a two-T4 session.
2. Run the install, model and start cells in order. The default
   `yue2-compact-imatrix` pack is the smallest offered in the notebook. The optional Hugging
   Face token is a secret: do not save it in a public notebook.
3. Edit the caption, lyrics, backend, model, seed and duration in the parameters
   cell. Leave lyrics empty for instrumental output. Set the backend and model
   to match your pack using the table below. Run the parameters and render cells.
4. Run the export cell after renders finish. Download `hot-step-export.zip` from
   Kaggle's output files. It contains the rendered files and a consistent SQLite
   database snapshot. Audio also appears in `/kaggle/working/outputs`.

## Storage

Kaggle's saved-output limit is 20 GB. Registry sizes below are decimal GB for
the files downloaded by each pack, excluding Windows DLLs; they reflect the
registry at the time of writing. The notebook prints the sizes from the release
it installs. Allow room for the release, CUDA libraries, downloads, generated
audio and the export zip as well as models. Packs share files, so downloading
more than one does not necessarily use the sum of their sizes.

| Pack | Backend | Model | Registry size | Of 20 GB |
|---|---|---|---:|---:|
| `yue2-compact-imatrix` | `yue2` | `Q4_K_M-imat` | 3.10 GB | 16% |
| `yue2-recommended` | `yue2` | `q8_0` | 4.59 GB | 23% |
| `yue2-full-precision` | `yue2` | `bf16` | 7.94 GB | 40% |
| `minimal` | `ace` | `acestep-v15-turbo-Q4_K_M.gguf` | 5.22 GB | 26% |
| `quick-start` | `ace` | `acestep-v15-turbo-Q8_0.gguf` | 9.14 GB | 46% |
| `xl-quality` | `ace` | `acestep-v15-xl-turbo-Q8_0.gguf` | 11.90 GB | 59% |
| `none` | — | — | 0 GB | 0% |

YuE2 pack totals exclude small companion licence files whose sizes are not in the registry.

The session disk is not persistent between sessions. Save or download anything
you want to keep before the session ends. The zip is an export, not an automatic
restore; it contains only the notebook's output audio and database snapshot.

## Related

- [Running on Google Colab](colab.md)
- [Model files](models.md)
