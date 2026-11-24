# Pertineo VFX for ComfyUI

Compositing-grade tools for ComfyUI – built by a compositor for real VFX and post-production pipelines: full resolution, image sequences, high bit depth, no shortcuts.

The nodes are **deliberately kept simple** – fewer moving parts, fewer ways to fail – so that they run stably and reliably in production. Where it matters, a correct and complete record takes priority over appearance.

| Group | Nodes |
|---|---|
| **Matting** | ViTMatte Tiled Refiner · ViTMatte Tiled (Sequence) · Trimap from Matte |
| **I/O** | Save Media (sequence + mask + video + audio, versioned) · Output Name · Load Image · Load Video · Load Image Sequence · Fit Frames to Model · Frames from Media · Save Matte Sequence (16-bit PNG / 32-bit EXR) · Empty Audio · Frames for Model |
| **Review** | Compare (A/B: side by side, stacked, wipe, difference, matte check) · Preview Frame (one frame large) |
| **Seam Repair** | Seam Detect · Seam Stabilize · Seam Interpolate · Seam Window + Seam Write (regenerate) · Overlap Blend – for the joins of chained generations (extend / upscale in sections) |
| **Loaders** | LoRA Loader + Info · Load Checkpoint / Diffusion Model / VAE / Text Encoder / Dual Text Encoder / ControlNet / Upscaler + Info |
| **Audit** | Collect Metadata · Production Context · Save Image + Metadata · Audit Chain (one breakdown for a whole job) · Audit External Step (work outside ComfyUI) · Model Info (deprecated since 1.5.0 – use the Loader + Info nodes) |

More tools will follow. Each group loads independently – if one fails (e.g. a missing dependency), the others keep working.

---

## Matting – ViTMatte at full resolution

Production-grade matting with [ViTMatte](https://github.com/hustvl/ViTMatte) at **full resolution** – no downscaling, no tile seams. Refine coarse mattes from video models (e.g. an LTX alpha) or keyers into clean, detailed edges for hair, motion blur and semi-transparency – in 4K and beyond.

### Why

At 4K a single ViTMatte pass does not fit into VRAM, and most implementations quietly downscale the image. Splitting into tiles by hand leaves visible seams, because every tile sees a slightly different context.

These nodes compute ViTMatte on **overlapping tiles** and blend them with smooth, normalized weights. Every pixel is a weighted average of all tiles that cover it, so the result is seamless – even where neighbouring tiles disagree.

### Nodes

| Node | Purpose |
|---|---|
| **Pertineo Trimap from Matte** | Builds a trimap from a coarse matte: cut at a threshold, erode inwards for the solid core, dilate outwards for the unknown band. Takes the matte as `MASK` or as `IMAGE` (with channel select – e.g. a matte rendered as RGB sequence). Optional core mask (forced foreground) and garbage mask (forced background; `invert_garbage` for a roto drawn around the subject). The preview shows the band as an overlay on the plate. |
| **Pertineo ViTMatte Tiled Refiner** | Refines a matte batch inside a workflow (plate `IMAGE` + trimap `MASK` → `MASK`). The refiner stage behind a video-model alpha such as LTX. |
| **Pertineo ViTMatte Tiled (Sequence)** | Reads plate and trimap folders frame by frame (PNG / TIFF / EXR) and writes the matte sequence. For long, high-resolution shots: never holds the whole sequence in memory and can resume after an abort. |
| **Pertineo Flat Background Key** | Keys a plain, flat background (e.g. the grey background of generated illustrations, stickers, emotes) without a model. Removes only background connected to the image border, so detached islands (confetti, sparkles, neon backdrop shapes) and background-coloured areas inside the subject stay. Soft edge from the colour distance plus despill (unpremultiply against the background colour). Outputs RGBA `IMAGE`, `MASK` and the despilled RGB. Mode *global*: difference key over the whole image, also inside outlines, with an optional protect mask. Works on image batches / video frames. |
| **Pertineo Transform & Over** | Transform (translate, scale, rotate around the layer centre) plus compositing onto a canvas, like Transform + Merge in Nuke, with layer modes as in Photoshop / Krita (over, under, plus, screen, multiply, max, min, difference). Optional placement by mask: draw where the layer should go, its visible part is fitted into the mask's bounding box. Layer alpha from RGBA or a mask (1 = opaque); without a canvas the result is a transparent RGBA layer. Outputs RGBA, premultiplied RGB and alpha. |

### Typical workflows

**Inside ComfyUI (e.g. behind an LTX alpha):**

```
source plate (full res) ─────────────────┬──► ViTMatte Tiled Refiner ──► Save Matte Sequence
coarse alpha (LTX) ──► Trimap from Matte ─┘    (reference_image = plate)
```

**Hybrid with a compositing app (Nuke, Natron, …):**

1. Render plate and a hand-tuned trimap as image sequences.
2. Run **ViTMatte Tiled (Sequence)** on both folders.
3. Read the matte back into your comp.

Example workflows are in `example_workflows/`.

### Inputs and color

| | Expected |
|---|---|
| Plate | RGB. PNG / TIFF in sRGB (8 or 16 bit), or EXR in scene-linear (converted to sRGB automatically, can be turned off). |
| Trimap | Grayscale, written **raw / linear**: 0 = background, 0.5 = unknown, 1 = foreground. |
| Output | Matte, linear. Read PNG as raw / linear. EXR stores the matte in R, G, B and A. |

One sequence per folder; frames are paired by the number in the file name (`name.1001.png`).

**Setting paths:** besides a folder you can paste the path of any frame of the sequence (e.g. copy a file in your file manager and paste it into the field), a `file://` URI, or a pattern like `name.####.png`, `name.%04d.png` or `name.$F4.exr` – the node uses the folder. Paths are checked when you press *Run*: a missing folder, a folder without numbered images or plate/trimap sequences without common frame numbers are reported on the node before anything is computed. The console shows the frame count and range of both sequences.

**Trimap pitfalls**

- Writing the trimap in sRGB turns 0.5 into ≈ 0.73 – write it raw / linear.
- Dithering adds noise to the three values – turn it off.
- ViTMatte only refines the **unknown band**. Anything inside the white core stays hard. If hair lies inside a coarse matte, erode the core further.

### Parameters

| Parameter | Default | |
|---|---|---|
| `model` | base | Base = best quality, Small = faster, less VRAM, Custom = your own weights (see *Model license*). |
| `custom_model` | – | Only for `model = custom`: folder of your own ViTMatte weights. |
| `tile_size` | 1024 | Largest size that fits into VRAM = best quality (more context). VRAM grows quadratically: ≈ 1536 fits into 32 GB, 2048 does not. |
| `overlap` | 256 | Overlap between tiles in px. More = smoother transitions. |
| `flip_tta` | on | Second, horizontally flipped pass, averaged. Calmer edges, twice the time. |
| `clamp_known` | on | After matting: alpha = 0 / 1 where the trimap is black / white. |
| `quantize_trimap` | on | Before matting: round the trimap to 0 / 0.5 / 1. Turn off for soft trimaps (behaves like the Nuke Cattery node). |

Tiles without any unknown area are skipped. The console logs per frame how much of the trimap is unknown and how many tiles were computed – the fastest way to spot a broken trimap.

### Notes

- ViTMatte works frame by frame. Fine hair can flicker slightly over time; a light temporal smoothing of the unknown band in comp helps.
- Out of VRAM: lower `tile_size` in steps of 256 and restart ComfyUI.
- Long 4K shots as `IMAGE` batches need a lot of RAM (≈ 100 MB per frame). For very long shots use the Sequence node.

### Model license – please read

The node code is GPL licensed, but the **model weights are not part of this repository** and come with their own terms:

- The default models are the official ViTMatte weights by hustvl ([vitmatte-base-composition-1k](https://huggingface.co/hustvl/vitmatte-base-composition-1k), [vitmatte-small-composition-1k](https://huggingface.co/hustvl/vitmatte-small-composition-1k)). Hugging Face lists them as Apache-2.0.
- However, they were trained on **Composition-1k**, which is built from the **Adobe Deep Image Matting dataset**. That dataset's license restricts models trained on it to **non-commercial use**. Other projects using models trained on this data state the same restriction, e.g. [FBA Matting](https://github.com/Zikun97/FBA_Matting) and [LibreYOLO's port of the same ViTMatte weights](https://huggingface.co/LibreYOLO/LibreViTMattes-matte).
- This applies to these weights wherever they are used – in ComfyUI, in Nuke (Cattery) or elsewhere.

Whether and how such dataset terms bind end users is legally not settled, and this is not legal advice. **If you use the default weights in paid client work, clarify this with your client or a lawyer first.** The node prints a short reminder to the console whenever it loads the hustvl weights.

**Own weights:** set `model` to `custom` and point `custom_model` to a folder with ViTMatte weights in Hugging Face format (`config.json` + `model.safetensors`) – e.g. weights you trained on your own data or licensed for commercial use. `custom_model` accepts an absolute path or the name of a subfolder in your `vitmatte` model folder.

---

## I/O

| Node | Purpose |
|---|---|
| **Pertineo Save Media** | Saves an image sequence, a mask sequence and videos in one go, all with the same name and version. Settings are grouped by name (`seq_…`, `mask_…`, `video_…`, `meta_…`); rarely changed ones are marked *advanced* (hidden by default where the frontend supports it). Folders are created automatically: `shot010_comp_v003.mov` with the folder `shot010_comp_v003/` (frames `shot010_comp_v003.1001.png`) right next to it, the mask as `shot010_comp_v003_mask/` and `_mask.mov`. Sequences in PNG 8/16 bit, TIFF 8/16/32-bit float, EXR half / float or JPG, written in parallel on several cores. Video through ffmpeg: *preview* (H.264 8 bit), *review* (H.265 10 bit), ProRes 422 HQ or ProRes 4444 (with alpha) – NVENC on NVIDIA GPUs where available. An optional **`audio`** input (e.g. from Load Video) goes into the image video – 24-bit PCM in .mov (lossless), AAC 320 kbit/s in .mp4 – cut or padded with silence to the video length; `video_audio` = *always* writes a silent track when nothing is connected (a base track for editing). **Sound as its own file** (`audio_write`, `audio_format`): `<name>_v003.wav` / `.flac` / `.mp3` next to the video – WAV 24 bit (default), WAV 32-bit float (keeps peaks above 0 dBFS), WAV 16 bit, FLAC 24 / 16 bit, MP3 320 kbit/s as a review copy (lossy, not sample-exact); with images in sync with them (their length at `video_fps`), **without images in full length – Save Media then saves audio only**, e.g. for music generation, with the waveform in the player (running playhead, time ruler, peaks above 0 dBFS in red) and in the audit PDF. Peak level, duration and clipped samples go into the audit report. **Alpha:** RGBA images keep their alpha (PNG / TIFF / EXR, ProRes 4444); `seq_alpha` = *straight* (default: the full RGB plus a separate alpha, premultiply in the comp), *premultiplied* (in linear light for EXR) or *auto* (EXR premultiplied as renderers write it, PNG / TIFF straight); `video_alpha` = *straight* / *premultiplied* for ProRes 4444; `seq_input_premultiplied` un-premultiplies RGB that already came in premultiplied; `seq_alpha_channel` decides RGB or RGBA: *from mask* (default – the connected mask becomes the alpha, no Join Image with Alpha, which inverts the mask; without a mask like *from image*), *from image* (RGBA stays RGBA) or *none* (always RGB). `mask_write` and `video_of` = *image + mask (2 videos)* write the mask as separate files – independent of the alpha. After the run the node shows a **player** (`preview` = *player*: a small H.264 copy, max. 540 px high, with sound, in ComfyUI's temp folder – your outputs are untouched; for audio only the **waveform with a running playhead and a time ruler**), or a still frame. Folder, name, version and date folder come from **Output Name** (without it: `<output>/render_v001`, `render_v002` …). A SHA256 list of every file (`sha256sum -c` compatible), `<name>.workflow.json`, the workflow embedded in the video's metadata, and one audit report for the whole output (connect Collect Metadata) – not one per frame. |
| **Pertineo Output Name** | Folder, name and version in one place – with a **preview of the file names before rendering**: select Output Name and run only it (right-click › *Queue Selected Output Nodes*) – the names appear on the node in a second, nothing is generated. The `preview` output carries the same text. Connect `output_name` to Save Media (to several, e.g. one for RGB and one for the matte – they share name and version; a node that writes only the mask names its .sha256 / audit files after the mask). *next free* = one more than the highest version of this name in the folder (incl. date folders), counting every output – sequence, mask, video, audit file; *fixed*; *off*. **A version already in the name is counted up in place** (`version_in_name` = *replace existing*, default): `sh010_comp_v01` → `sh010_comp_v02`, digits and spelling kept (`.v003`, `-V2` …), the last one if there are several; *next free* goes above the version in the name and above everything in the folder. Without a version in the name, or with *append*, `_v001` is added at the end. Optional date folder (`2026-11-04/`). **Template:** *Workflow › Browse Templates › comfyui-pertineo-vfx › io_save_media_with_output_name* inserts loader, Output Name and Save Media ready-wired. |
| **Pertineo Load Video** | Loads a video (MOV, MP4, MXF, MKV …) through ffmpeg in full bit depth – 10- and 12-bit sources keep their precision, ProRes 4444 keeps its alpha (mask output). Exact frame range by frame index (`first_frame`, `frame_count`, `every_nth`), color matrix from the file, no scaling. Upload into the input folder or give a full `path` (e.g. on a NAS). Outputs `frame_count`, `fps`, `folder`, `folder_root` (see Load Image Sequence), `name` (for Output Name), width, height and the **`audio`** of the loaded range (original sample rate and channels; silence of the same length if the file has no audio). `frame_count` counts output frames, also with `every_nth`. |
| **Pertineo Load Image** | Loads one image from the input folder (with upload) or from any `path` (e.g. a render on the NAS) in full precision – 16-bit PNG / TIFF and EXR stay 16 bit / float (the core Load Image reduces them to 8 bit). Outputs `folder`, `folder_root` (see Load Image Sequence), the file `name` (for Output Name), width and height. Mask from alpha (inverted like Load Image, or as stored) or a color channel. |
| **Pertineo Load Image Sequence** | Loads a numbered sequence (PNG / TIFF 8 or 16 bit, EXR) in full precision, with first and last frame as real frame numbers (e.g. 1001–1100). Outputs `IMAGE`, a `MASK` from a chosen channel (red / green / blue / alpha / luminance, read raw), the first frame number, the frame count, the loaded `folder`, **`folder_root`** – the folder above the sequence folder (and above a date folder), for Output Name's `output_folder`, so a new version is written next to the loaded one instead of inside it – and the sequence `name` without frame number (for Output Name). EXR images are converted to sRGB (optional); missing frames stop with an error, or are held / skipped. Shows the middle frame of the range as a preview on the node after loading – or, with `preview_type` = *player*, a player of the loaded range (small H.264 copy at `preview_fps`). Only reloads when the files change. |
| **Pertineo Save Matte Sequence** | Writes a matte batch as a numbered sequence in 16-bit PNG or 32-bit float EXR, with a configurable start frame (default 1001), written in parallel on several cores. ComfyUI's standard Save Image only writes 8 bit. Connect `folder` from Load Image Sequence to `source_folder` to write next to the source automatically: folder `shot_v01` → `shot_v01_matte`; with an empty `filename_prefix` the files are named after the source as well (`shot_v01.1001.png` → `shot_v01_matte.1001.png`). Suffix configurable. |
| **Pertineo Empty Audio** | Silent `AUDIO` track whose length matches a sequence (`frame_count` / `fps`), for video models such as LTX that expect an audio input. |
| **Pertineo Frames for Model** | Central frame range: first and last frame are adjusted so the length fits the video model (LTX 8n+1, Wan 4n+1, MiniMax H3 17n+5 or a custom rule). Connect `first_frame` / `last_frame` to the loaders and Save Matte Sequence, `length` to the model and Empty Audio. |
| **Pertineo Fit Frames to Model** | Brings an image batch – with its mask and audio – to a length the video model accepts (LTX 8n+1, Wan 4n+1, MiniMax H3 17n+5, custom). Too long: frames are cut at the end (or start). Too short (`rounding` *up*, default): extended by **hold last frame**, hold first frame, **bounce** (backwards and forwards) or **loop**; audio gets silence (with *loop* the sound repeats). `original_length` tells you how many frames to keep after generation. |
| **Pertineo Frames from Media** | Frame count for the video model taken from the **length of a medium**: an `images` batch, a `video` (core `VIDEO`, e.g. ComfyUI's Load Video) or `audio` (e.g. a music track). Images: one image = one frame; video and audio: duration × `fps`, rounded up so the whole sound is covered. The result fits the model rule (LTX 8n+1, Wan 4n+1, MiniMax H3 17n+5, custom); `rounding` *up* by default. With several inputs connected, `source` decides (auto = images > video > audio). Optional `max_length` caps the result at the largest valid length below it. Outputs `length`, `original_length`, `difference`, `seconds`, `fps`, `first_frame`, `last_frame`. The media itself is not changed – to cut or extend frames use Fit Frames to Model. |
| **Pertineo Compare** (*Pertineo/Review*) | Renders an A/B comparison as a new image batch – **side by side**, **stacked**, **wipe** (fixed split, vertical or horizontal), **difference** (heatmap or colour, with gain) or **matte check** (a matte over A as red / green overlay, A cut out on a checkerboard, or the matte alone). Labels and the frame number are burnt in. The shorter input holds its last frame; B is fitted into A's size without distortion. Watch it in Save Media's player or write it out as a review video. (No interactive slider – that would need a frontend extension.) |
| **Pertineo Preview Frame** (*Pertineo/Review*) | Shows **one** frame of an image and / or mask batch large on the node – middle, first, last or any frame by `index` (−1 = last) – instead of the whole batch: image, mask, side by side, red mask overlay or cut out on a checkerboard, with the frame number. Outputs the chosen frame (image + mask) and its index – **only that one frame**, not the batch: use it as a side branch for viewing, not between loader and saver. |

**Naming (Output Name).** `filename` is a template: `{name}` is replaced by the linked `name` (e.g. from Load Image Sequence), so `{name}_comp` turns `shot010_plate.1001.png` into `shot010_plate_comp_v001.1001.png`. Without a linked name, `{name}` becomes `render`. **`suffix`** adds a word at the end of the name (`upscaled` → `sh010_plate_upscaled`; with a version already in the name it stays in place: `sh010_v02_upscaled`, otherwise `_v###` follows: `sh010_plate_upscaled_v001`; `version_mode` *off* = no version at all). Names are made pipeline-safe: `ä` → `ae`, `ß` → `ss`, accents dropped, spaces and other characters → `_` (`clip 002 (1)` → `clip_002_1`). With *next free*, every queue writes a new version. **HDR:** PNG, TIFF 8/16, JPG and video are always 0–1; EXR (half or float) and TIFF 32-bit float keep values above 1 when `clamp` is off.


---

## Seam Repair – joins of chained generations

Long shots are often generated in sections: a video model extends the shot run by run (each run sees the last frames of the one before), or an upscaler works through the shot in overlapping chunks. Where the sections meet, the result can jump – a jerk, a zoom step over a few frames, a duplicate frame, a change in sharpness. These nodes find and repair that **on the image sequence itself** (EXR, PNG, TIFF, JPG – format, bit depth and alpha are kept), without loading the whole shot. Seam frame numbers always mean the **first frame of the new section** (the cut between t-1 and t). The source is never changed; every repair writes a new, complete sequence.

| Node | Purpose |
|---|---|
| **Pertineo Seam Detect** | Finds the seams: compares every frame with the previous one at low resolution (optical flow) and measures its sharpness. Four kinds: one-frame **jumps**, changes of **speed / direction**, steps in **quality** (sharpness) and **duplicate** frames (stutter). Graph on the node (coloured by kind), a readable report incl. the strongest frames below the threshold (`sensitivity`), and `seams` as a list for the repair nodes. Reads the files itself – long sequences need very little RAM. |
| **Pertineo Seam Stabilize** | For **zoom steps, jerks and drift** – like *Tracker › smooth › Stabilize on the difference* in Nuke. Around each seam (± `window` frames, or a range `1650-1700`) the global motion is measured with optical flow and turned into a camera path; `position`, `rotation`, `scale` and `perspective` (keystone / tilt, like a corner pin) are smoothed separately, and **only the difference** is applied as one bicubic warp at full resolution. **The real frames are kept** (HDR values too) – the anchor frames at both ends of each window and every frame outside stay bit for bit as they are. `morph` (experimental) adds a local pass for parts that jump on their own. `detail_seams` matches the sharpness after a seam to the frames before it, band by band (fine to coarse) – e.g. where an original plate meets an extension from a lower-resolution draft. With `detail_mode` = *deflicker (whole sequence)* the sharpness of **every** frame is brought to its smoothed course over time (± `deflicker_window` frames) instead – soft frames are sharpened band by band, frames that stick out are calmed down; for sharpness that pulses through a chunked or interpolated shot. A chart on the node shows each path before (grey) and after (orange); the report lists every jump before → after. |
| **Pertineo Seam Interpolate** | For **short jerks and duplicate frames**: replaces `radius` frames on each side of a seam by in-betweens from a frame interpolation model (FILM or RIFE, loaded with ComfyUI's *Load Frame Interpolation Model*), calculated from the clean frames on both sides – the jump becomes an even movement. The replaced frames are invented (straight, even motion between the anchors); EXR frames are limited to 0–1. |
| **Pertineo Seam Window** + **Seam Write** | **Regenerate** across a seam with a video model (e.g. an LTX inpaint workflow): Seam Window cuts a window around seam number `seam_index` (bridge frames on the cut + `context` frames on both sides, length 8n+1) and gives first / last frame and a temporal inpaint mask; Seam Write puts the regenerated bridge back into a complete copy of the sequence and crossfades over `feather` frames. `seam_index` counts up per run – queue `run_count` runs for all seams. |
| **Pertineo Overlap Blend** | Joins sections saved as **separate sequences with overlapping frame numbers** (e.g. every run as its own version) into one sequence and blends across the overlap instead of cutting: `flow (morph)` warps both takes towards each other along the optical flow while they are mixed (no double image), `cross-dissolve`, or `hard cut`. `blend_frames` = length of the transition, centred in the overlap (0 = whole overlap). |

**Which one when?**

| Seam | Node |
|---|---|
| Zoom step, jerk or drift that builds up over several frames | Seam Stabilize |
| One-frame jerk, duplicate frame | Seam Interpolate (or Seam Stabilize with a short window) |
| Sharper / softer section after a seam | Seam Stabilize › `detail_seams` |
| Sharpness that pulses through the whole shot | Seam Stabilize › `detail_mode` *deflicker* |
| Content that does not match (shape, lighting) | Seam Window + Seam Write (regenerate) |
| Sections still saved separately with their overlap | Overlap Blend first, then the others for what is left |

**Output of Seam Stabilize and Overlap Blend:** folder and name from **Output Name**, or next to the source as `<source>_stabilized_v001/` / `<source>_blend_v001/` (the source keeps its own version in the name). Unchanged frames are taken over as **hard links** (no extra disk space; `unchanged_frames` = *copy* for fully independent files), and next to the sequence there are `<name>.sha256`, `<name>.workflow.json` and a text report. The `folder` output goes straight into the next node.

Needs OpenCV (`cv2`) – the same package Save Media uses for PNG / TIFF. Seam Stabilize and Overlap Blend download nothing; Seam Interpolate uses ComfyUI's frame interpolation models. RAM for Seam Stabilize: a 4K frame in float takes about 130 MB, so a window of ±25 frames needs around 7 GB.

---

## Audit – document how an image was made

Nodes that record **what an image was made with** – for clients, license questions, studio GenAI reviews and your own traceability – and save image and report with the **same base name**.

```
… ──► VAE Decode ──┬──────────────────────────────► Save Image + Metadata ──► shot_001.png
                   └─► Collect Metadata ──text/json─┘                         shot_001.audit.txt / .json / .pdf
Production Context ──┘
```

| Node | Purpose |
|---|---|
| **Pertineo Collect Metadata** | Reads the executed graph at run time (no widgets needed) and collects: environment (ComfyUI, frontend, Python, torch, CUDA, GPU, OS), every model file with **SHA256** and **AutoV2** (Civitai short hash), **source / license / commercial use** from your `model_info` table, custom node packages with versions, API nodes, sampler settings (seed, steps, cfg / guidance, sampler, scheduler, denoise, latent size), positive and negative prompts per sampler, and source / generation / final resolution (plus frames, fps and duration for video). In addition: input files with SHA256, bypassed / muted / unconnected nodes (listed as *not part of the run*), seed control mode, the settings of every executed node (credentials redacted), save nodes, workflow type, identity-related capabilities (face swap, identity adapters, voice / lip-sync …), reproducibility, and **findings with severity and the department they belong to**, an indicative **triage (A–D)** and five **guiding principles**. Adds five manual audit fields. Outputs `metadata_text` and `metadata_json`, and passes `output_image` through at **`image`** – one cable to Save Image + Metadata carries image and metadata (put Collect Metadata directly before Save: it runs on every queue, so nodes after it do too). **Sound** (music / speech generation): connect the generated audio to **`output_audio`** – it makes the audit run after the generation, records duration, sample rate and channels, and passes the sound through at **`audio`** to Save Media. Audio latents (length in seconds) and the style tags / lyrics of music models such as ACE-Step are read as well; the workflow type shows *text-to-audio* / *audio-to-audio*. Sound that goes **into** a workflow (the audio track for a video model, a lip-sync reference …) connects to **`source_audio`** – duration, sample rate and channels go into the report, with a note when its length differs from the video. |
| **Pertineo Production Context** | Declares the production context: production, project / episode, shot, purpose (ideation … final deliverable), final result, story-critical, execution environment, unreleased material, personal data, talent likeness / voice, third-party material, trademarks, union / guild-covered work, whether external tools store / train on the data, which approvals and consents are on file, and the reviewers. Connect to `production_context` of Collect Metadata. Everything here is recorded as **declared**, never as verified. Each setting is explained [below](#production-context--what-each-setting-means). |
| **Pertineo Save Image + Metadata** | Saves the images plus `.audit.txt` and/or `.audit.json` with **guaranteed identical base names**: the counter skips every number where an image or report already exists, so `name_004.png` can never sit next to `name_003.audit.txt`. Every image of a batch gets its own pair (the report states the batch index). Never overwrites. PNG 8 bit, PNG 16 bit or EXR 32-bit float. Embeds prompt and workflow like the core Save Image node. Optional **PDF** of the report (A4, with a thumbnail). Records the **SHA256 of the saved image** in the report, so a later workflow that loads it can be linked to this one. |
| ↳ *with Output Name* (1.5.0) | Connect `output_name` from **Pertineo Output Name** to name and version stills like videos: one image → `<name>_v003.png`, a batch → `<name>_v003_01.png`, `_02` …; linked names, suffix, version in the name (`v01` → `v02`), date folder and the name preview all work the same. Without it, the `<prefix>_001` counter works as before. |
| **Pertineo LoRA Loader + Info** | Loads a LoRA like the core LoRA loader and additionally outputs what your `model_info` table says about it: `trigger_words` (comma-separated, ready to join into a prompt), `base_model` and a short `info` text with license and source. The LoRA is chosen only once, so loader and info always match. `clip` is optional (model-only LoRAs). A missing entry never stops the run. |
| **Pertineo Load … + Info** (1.5.0) | Checkpoint, Diffusion Model, VAE, Text Encoder, Dual Text Encoder, ControlNet, Upscaler: loads the model with ComfyUI's own loader – same inputs (file list, `weight_dtype`, CLIP `type`, `device` …), same result, new ComfyUI options appear automatically – and additionally outputs `name`, `base_model`, `trigger_words`, `recommended`, `license` and an `info` text from your `model_info` table. One node instead of a loader plus an info node. |
| **Pertineo Model Info (…)** | *Deprecated since 1.5.0 and hidden in the node library (existing workflows keep working; ComfyUI's setting for deprecated nodes shows them again).* Look up your own records without loading anything: one node per model type (LoRA, Checkpoint, Diffusion Model, VAE, Text Encoder, ControlNet, Upscaler), each with the same file list as the matching loader. Outputs `name`, `base_model`, `trigger_words`, `recommended`, `license` and an `info` text – connect `info` to *Preview Any* to read it. Useful for LoRAs loaded by other loaders and for recommended settings of a checkpoint. Not listed as a model in the audit report, as it loads nothing. |

An example is in `example_workflows/audit_example.json`.

### Example report (shortened)

The `.txt` is laid out for people: the indicative triage and the open points first, then the declared production context, the models and their licenses, inputs, how the image was generated, outputs, inactive nodes, guiding principles, your own declarations, and the technical environment last. The `.audit.json` holds the same content for machines (plus all node settings and the workflow) – for tools such as the planned audit chain; the optional `.audit.pdf` is the `.audit.txt` on A4 pages, with long lists shortened (the header then says so).

```
AUDIT REPORT – Jane Doe (Example Studio)
══════════════════════════════════════════════════════════════════════════════

  File              shot010_001.png (image 1 of 2)
  Saved             2026-10-23 16:24:40 (UTC+02:00)
  Image             6144 x 4096 · png (16 bit)
  Folder            <output>/job_x
  SHA256            3f1c…(64 characters)…9a0e
  Author            Jane Doe
  Company           Example Studio
  Purpose           Character insert, shot 010
  Production        Example feature


INDICATIVE TRIAGE ────────────────────────────────────────────────────────────

  [ C ]  WRITTEN APPROVAL INDICATED
  Why               2 written-approval trigger(s)
  Open points       Production / studio approval 2 · Legal / rights 1
  Findings          2 high · 1 medium · 2 low
  Model licenses    5 commercial use yes · 1 covered by separate license · 0
                    restricted / unclear · 1 UNKNOWN / NOT VERIFIED · 0 conflicts
  Reproducibility   reproducible

  Indicative – not an approval and not legal advice. Scale and terms: see
  LEGEND at the end.


TO CHECK ─────────────────────────────────────────────────────────────────────

  • [HIGH] Generated material is intended for the final / published result –
    written approval is usually required.
      → Production / studio approval · declared
  • [MEDIUM] 1 of 3 model(s) without source / license in the model_info file:
    clip_l.safetensors
      → Legal / rights · external evidence required
  • [LOW] MiniMax H3: commercial use 'restricted' under the public license –
    covered by a separate license (agreement 2026-07). Keep the agreement on
    file.
      → Legal / rights · declared
  …


MODELS (3) ───────────────────────────────────────────────────────────────────

  1. Diffusion model – MiniMax H3
    File              diffusion_models/minimax_h3_t2i.safetensors
    SHA256            9d5b02fa8990d1b776a54022fd672f6a5f2fdaa2ea151cca7a8a71e68b618b7d
    AutoV2            9D5B02FA89
    Source            https://huggingface.co/…
    License           …
    Commercial use    restricted
    License checked   2026-10-24
    Separate license  yes – agreement 2026-07
    Family row        *minimax?h3*

  2. Text encoder
    File              text_encoders/clip_l.safetensors
    SHA256            7a3d14a7c65f670af67528e455e9e80011c10bc036d3d213c17375968aa78207
    License           UNKNOWN / NOT VERIFIED
  …


GENERATION ───────────────────────────────────────────────────────────────────

  Workflow type     image-to-image
  Seed control      fixed

  KSampler
    Seed              0
    Steps             30
    …


GUIDING PRINCIPLES (INDICATIVE) ──────────────────────────────────────────────

  P1  Output does not replicate unowned or copyrighted material
      → UNKNOWN / NOT VERIFIED – inputs not fully declared; the output itself
      needs visual review
  P2  Tools do not store, reuse or train on production data
      → YES – no API / cloud nodes in the run (observed)
  …


LEGEND ───────────────────────────────────────────────────────────────────────

  Grade – what has to happen before the material is used:
    A  LOW-RISK CANDIDATE – …
    B  REVIEW REQUIRED – …
  > C  WRITTEN APPROVAL INDICATED – …
    D  INDETERMINATE – …
    X  BLOCKED – …
  …
```

The report is meant to stay readable: node numbers and all node settings are in the `.audit.json`; the `.audit.txt` / `.audit.pdf` show what a reviewer needs. The `.audit.txt` is always complete (every inactive node, every prompt text in full); the PDF lists up to five inactive nodes and shortens texts over 512 words. Scale, severity and evidence terms are explained once, in the **LEGEND** at the end of every report.

### Findings, triage and guiding principles

Every open point is a **finding** with a severity (`critical`, `high`, `medium`, `low`), the **department** it belongs to (Legal / rights, Talent & consent, Data protection / IT security, Production / studio approval, VFX supervision / QC, Documentation) and its evidence class: `observed` (seen in the graph), `derived` (concluded from it), `declared` (your statement in the model_info file or Production Context) or `external evidence required`.

Everything that is not known is shown as **`UNKNOWN / NOT VERIFIED`** – never as an empty field, a question mark or silently left out.

**Two scales, two questions.** The severity (`critical` > `high` > `medium` > `low`) rates **one finding**. The grade (A, B, C, D, X) answers **what has to happen before the material is used** – it is a next step, not just a risk level. That is why grade B can come from medium as well as from high findings.

The **indicative triage** sums this up – like a traffic light (the report prints this scale with the current grade marked):

| | | When |
|---|---|---|
| **A** | Low-risk candidate | Declared as ideation / temporary reference / R&D, not in the final result, no trigger, no open point of medium severity or higher. |
| **B** | Review required | Open points remain (unknown licenses, API nodes, undeclared answers, internal asset or marketing use …). |
| **C** | Written approval indicated | A typical trigger for written approval: final deliverable or final result, story-critical in the final result, unreleased material or personal data sent to a cloud service, talent likeness or voice, union / guild-covered work, third-party material without documented rights, external tools that train on the data, or a model license that is unknown for published material. The triage box lists every point that needs written approval and whether it is **covered** (e.g. by a written studio / client approval or consent on file – the findings then become *low*) or **OPEN**. When all are covered the grade reads **C – APPROVAL ON FILE**. Points the studio approval does not cover (talent without consent, trademark clearance before publication …) stay open. |
| **D** | Indeterminate | Production Context connected, but purpose and final result both unknown. |
| **X** | Blocked | A **critical** finding: the use as declared is not permitted – e.g. a model whose license does not allow commercial use, without a separate license, in published material. An approval cannot fix this; only a license from the rights holder or a change (e.g. another model) can. Critical always means X. |

**Model licenses count in the grade.** How much depends on whether the result is published (final result `yes`, purpose `final deliverable` or `marketing / publicity`):

| Model license | not published (moodboard, R&D, internal) | published |
|---|---|---|
| commercial use `no`, no separate license | high → B (note: commercial client work may count as commercial use even internally) | **critical → X** (license conflict) |
| license or commercial use `UNKNOWN / NOT VERIFIED` | medium → B | high, written check indicated → **C** |
| `restricted` / `unclear` | medium → B | high → B (check revenue limits, territories …) |
| `no` / `restricted` + separate license `yes` | low | low (keep the agreement on file) |
| `yes` | – | – |

The triage box also shows a one-line summary: `Model licenses  5 commercial use yes · 1 covered by separate license · 0 restricted / unclear · 1 UNKNOWN / NOT VERIFIED · 0 conflicts`.

Below it, **Commercial use** answers one question from the model licenses alone – would these models allow commercial use of the result? `OK` (all allow it, separate licenses included), `CHECK TERMS` (restricted / unclear, e.g. revenue limits or territories), `NOT PERMITTED` (a model says no and no separate license is recorded) or `UNKNOWN / NOT VERIFIED`. The worst case wins. This line is shown with and without a Production Context; it is not a grade.

**Without a Production Context** there is no triage: the report header says `Triage: not assessed – no Production Context connected`, and the triage, production context and guiding principles sections are left out. All other findings (licenses, API nodes, credentials, identity capabilities …) are listed as usual.

The five **guiding principles** (P1 output does not replicate unowned material, P2 tools do not store / train on production data, P3 secured environment, P4 temporary material, P5 no talent or union work replaced without consent) are answered `YES` / `NO` / `UNKNOWN / NOT VERIFIED` with the reason. `YES` needs evidence or an explicit declaration – never just the absence of a contrary finding.

**Triage and principles are an orientation for the people who decide** – derived only from your declarations and the graph. They are not an approval, not legal advice and not an official studio or vendor assessment. The report says so in every file.

### Production Context – what each setting means

Answer for **this workflow**. Everything is your declaration; leave `unknown` rather than guess – the report then shows `UNKNOWN / NOT VERIFIED`. "Final result" means the finished, published work: a film or episode, but equally an ad, packaging or print.

| Setting | Meaning | Effect on the assessment |
|---|---|---|
| `production_title`, `project_episode`, `shot_asset`, `vendor_department`, `audit_requester` | Who and what the work is for. | Shown in the report header; no effect on the triage. |
| `purpose` | What the output of this workflow is for. | `ideation / moodboard`, `temporary reference`, `research and development` are low risk (A possible). `internal production asset`: intermediate step – with final result `yes` a note to audit the final step as well. `marketing / publicity`: finding for public use. `final deliverable`: written-approval trigger (C). `unknown`: finding; with final result also unknown → D. |
| `in_final_cut` | Whether generated material – or anything derived from it – appears in the final result. | `yes` → written-approval trigger (C), P4 NO. `no` with a low-risk purpose → P4 YES. |
| `story_critical` | Generated elements carry the story or are prominent (key character, hero product, main set). | Only counts together with final result: `yes` + `yes` → C; `yes` + `unknown` → finding (B); `yes` + `no` → no finding (a moodboard for a key scene is not a risk). |
| `execution_environment` | Where the workflow ran. `auto` = local workstation, or `mixed` when API / cloud nodes are in the run. | Local workstation, private studio server, enterprise-secured cloud → P3 YES. Public / consumer cloud → finding, P3 NO. |
| `unreleased_material` | Unpublished footage, scripts or designs of the production in the inputs. | Locally (no API / cloud) → low finding "check that the client contract allows AI processing". Sent to a cloud service → C. |
| `personal_data` | Images, voices or data of identifiable people in the inputs. | As above; locally with the note that data-protection law still applies. |
| `talent_likeness_or_voice` | Face, body, performance or voice of a real performer used or changed. | `yes` → C (with consent on file: noted, still C). Also decides how identity-related nodes (face swap, lip-sync …) are rated. P5. |
| `third_party_copyright` | Material you do not own in the inputs (stock, stills, artwork by others). | `yes` without rights documentation or legal clearance → C, P1 NO. `unknown` → finding. |
| `trademarks_brands` | Third-party logos, brand names, products or packaging – in the inputs or likely in the output. | `yes` / `unknown` without legal clearance → legal finding; for published material it is a written-approval point (C, "trademark / brand clearance"); clearance on file → low. P1. |
| `union_covered_work` | Performance or work under a union or guild agreement (e.g. SAG-AFTRA actors, WGA writers). | `yes` → C; without union approval P5 NO. |
| `external_tools_train` | Whether an external service may store, reuse or train on inputs or outputs. | `yes` → C, P2 NO. `unknown` with API nodes in the run → finding. |
| `input_rights_documented`, `talent_consent`, `union_approval`, `studio_approval`, `legal_approval` | Is a **document** on file? `yes` only if you can show it (contract clause, e-mail, signed form); a verbal OK is `no` or `pending`. A job order alone ("design the label") is not a GenAI approval. | Soften the related findings: rights documentation / legal clearance for third-party material and trademarks, consent for talent, studio approval for the written-approval triggers (they become low, grade "C – approval on file"). `pending` keeps the finding open. |
| `creative_reviewer`, `technical_reviewer`, `rights_reviewer` | Who checked the result (name or role). | Empty creative / technical reviewer → low finding. |
| `context_notes` | Anything else – e.g. what is pending and with whom. | Printed in the report. |

The same explanations are in the tooltips of the node.

### Credits

Every report lists the credits of the run: each model with creator and license, each node package with publisher, license and repository, and the attribution your licenses require (column *Attribution* in the model_info table).

- **Node packages:** read from the installed package itself (`pyproject.toml`, LICENSE file, git remote). Nothing to maintain.
- **Models:** your model_info table is preferred – enter a creator there only when you want to state it explicitly. If the table has none, the creator stated in the model file is used (safetensors `modelspec.author`, GGUF `general.author` / `general.organization`). The report names the source: `(model_info)` or `(from the file)`.
- A license stated inside a model file is shown as *License in file … (not verified)*. It never replaces your table and does not change the grade – only your table counts as a checked statement.
- Node package licenses concern the code, not your images, so they are listed for transparency and do not affect the grade.

### Multi-step work

Audit **every step**. An intermediate step (e.g. a layout or an asset) is `internal production asset`; the step that makes the finished result is `final deliverable`. Save Image + Metadata writes the SHA256 of each saved image into its report. When the next workflow loads that image, the same SHA256 appears there under *Input files* – the two reports are linked without any extra bookkeeping.

**Steps and iterations are two different things.** `step` on Collect Metadata names the position in the pipeline (`01 – layout`, `02 – character insert`, `03 – upscale`) and stays the same for every iteration of that step. Each run of a step – a re-run, a variant, a take – is an iteration of its own: it is told apart by file name, time and the SHA256 of the saved image. Remarks on one iteration ("v03 – warmer light") go into `notes`. Which iteration went on is visible from the hashes: only its output SHA256 appears as an input of the next step. `step_description` is the breakdown line of the step.

**Pertineo Audit Chain** puts the steps together. Give it the **final file** (image, video, audio, one frame of a sequence) or its `.audit.json`, and the folders where the reports of the earlier steps are (`search_folders`, searched with all sub folders; empty = the folder of the final file, the ComfyUI output folder and the ComfyUI input folder). It walks back from the final report: every input is looked up by its SHA256 among all reports – exactly the file another step wrote – and so on to the first step. Run the node on its own; it does not need the workflows that made the files. It writes `<name>_chain/` next to the final file with `<name>.chain_v001.txt`, `.json` and `.pdf` – every run a new version (`if_exists` = *new version*), or the newest replaced (*overwrite*). The **PDF** opens with the final result as a picture, the strictest triage as a coloured badge, the key facts and **the chain as a node graph of small pictures** (sources at the top, the final step at the bottom, like a node graph in Nuke: parallel branches – e.g. product and character – side by side, merging where a step uses both; outside sources and gaps as amber boxes; coloured by triage); then every step with its picture (an image itself, the middle frame of a video or sequence, the waveform of a sound) and its facts, the models as a table, outside sources, gaps and open points. `pdf_content`: *audit* – the complete record in one PDF `<name>.chain_v001.audit.pdf` (overview, graph, per step the full disclosure and the assessment); *breakdown* – the overview `<name>.chain_v001.breakdown.pdf` (graph, per step what was done, where the inputs come from, the main models with commercial use and the grade – no prompts or settings); *audit + breakdown* – both as separate files. `pdf_prompts` (audit): *shortened* or *full*. `pdf_assessment`: *with triage* (production context, approvals – covered or OPEN –, every finding with severity and department, guiding principles, grade legend) or *without triage* (documentation only). `write_overview` adds `<name>.chain_v001.overview.pdf`: a neutral listing with no grades, findings or licenses. `title`: your own heading for the PDFs (the version line above it stays). `audit_layout`: *by topic* (default) gathers the whole chain per subject – summary and responsibilities, graph, production context (one field per line, identical contexts merged), approvals, findings and guiding principles, all models and licenses in one table, inputs and provenance, environment and node packages, generation settings, prompts, outputs; *by step* goes step after step. The `.txt` / `.json` always contain everything. The breakdown contains:

- **Summary** – number of steps, the **strictest triage of the whole chain** (one blocked step decides for everything), models with their commercial-use status, outside sources, gaps, iterations not used, open points.
- **Steps** S1 (earliest) … Sn (final) – `step` and `step_description`, purpose, workflow type, output, report, every input with its origin (`<- S2`, *outside source*, or *GAP*), models with license, triage, reproducibility, and the **iterations that were not used** (same folder and same `step` – or, without a step name, the same file name without counter).
- **Models in the chain** – each model once, with license, notes and the steps it was used in.
- **Outside sources and gaps** – inputs that no audited step made (photos, references, files from other software: document their origin and rights) and inputs that were probably made by an earlier step but changed in between, e.g. edited in Krita – the link breaks there, a close file name is shown as a hint, never as a verified link.
- **Open points** – the open needs of all steps, grouped.
- **Disclosure per step** – purpose, ComfyUI version and environment, node packages, APIs, every model with role (foundation model, LoRA with strength, ControlNet, IP-Adapter, upscaler, VLM …), file, SHA256, source, license and commercial-use status, reference-image sources, prompts and negative prompts, prompt writers, seed (and seed mode), sampler / scheduler, steps, CFG or equivalent, denoise, source / generation / final resolution, video duration and frame rate, external software and changes outside ComfyUI. Whatever a report does not establish is written as **UNKNOWN / NOT VERIFIED** – never left blank, never guessed.
- **Disclosure checklist** – as its own files `<name>.chain_v001.checklist.txt` and `.checklist.pdf` (`write_checklist`), not in the chain PDF: the 30 usual disclosure items for the whole chain – given, not applicable in which step (e.g. no seed or prompt in a step that only cuts a matte), or UNKNOWN / NOT VERIFIED in which step – incomplete items first, with how to close them.

**Pertineo Audit External Step** closes the gaps that come from work outside ComfyUI. Your declarations are recorded as statements – not as something ComfyUI saw.

- *external step*: give the file made or edited outside ComfyUI (a photo, a Krita / Nuke / Photoshop edit – exactly the file the next step loaded) and, if it was made from other files, those `source_files`. With `step`, `purpose`, `software`, `changes` and `origin_and_rights` the node writes `<name>.audit.json` next to the file (plus `.audit.txt` / `.audit.pdf` with `write_txt` / `write_pdf`), with the SHA256 of the file and its sources. The chain links it like any other step: an edited file is no longer a *GAP* but a declared step between the two ComfyUI steps; a photo is no longer an *outside source* but a step with its origin and rights.
- *both modes*: `external_ai` (*no* / *yes*) with `external_ai_tools` declares an AI used outside the ComfyUI run – e.g. Claude or ChatGPT writing or refining the prompts. The chain shows it next to the prompts and asks for it in the checklist for every step with prompts. `fps` gives the frame rate of an image sequence (it carries none); for MP4 / MOV files the chain reads duration and frame rate from the file itself.
- *amend report*: give an existing report (or the file it belongs to) and fill in what was left empty there – purpose, software, changes, origin / reference sources (`none` is an answer). A filled text field **replaces** the report's value, an empty one keeps it. `source_files` **adds** input files the report did not record – give only the missing ones; files already listed are ignored, nothing is removed (e.g. the music of a video made before 1.8.0: the chain then links the music step). The node writes `<report>.amend.json` (plus `.amend.txt` / `.amend.pdf`) next to the report; the report itself is never changed. The chain shows these values as *added later* with the date. Values the workflow did not record (resolution, CFG …) cannot be amended – they stay UNKNOWN / NOT VERIFIED.

Works with every report from 1.4.0 on (`.json`), also with Save Media outputs (videos, sequences, audio).

### What the assessment is based on

- **The workflow itself** (observed): executed nodes, models and their hashes, input files, settings, API nodes.
- **Your declarations** (declared): the model_info table and the Production Context. They are recorded as stated – Pertineo VFX does not check them.
- **The rule set** – which answers raise which finding, grade and principle. It follows publicly documented industry practice:
  - the five guiding principles and the written-approval cases in Netflix's partner guidance [*Using Generative AI in Content Production*](https://partnerhelp.netflixstudios.com/hc/en-us/articles/43393929218323-Using-Generative-AI-in-Content-Production) (published August 2025),
  - the consent requirements for digital replicas and AI in the 2023 SAG-AFTRA TV / Theatrical agreement ([SAG-AFTRA: *Digital Replicas 101*](https://sagaftra.org/files/sa_documents/DigitalReplicas.pdf)),
  - general data-protection principles (data that leaves the machine vs. data that stays local),
  - and practical calibration in a VFX pipeline (e.g. moodboards and local processing are not treated like final deliverables).

**Rules as of 2026-10-25** (the date is also printed in every report). Studio guidelines, union agreements and laws change; the rule set does not update itself. It is an orientation, not a complete legal checklist and not legal advice – the governing documents of each production always prevail.

### How values are found

- **Linked widgets** (e.g. steps and cfg from *KSampler Config (rgthree)*, a seed from a primitive or seed node, a value behind a boolean switch) are followed upstream to the constant. If a value is **computed** (text concatenation, math, an LLM, trigger words from LoRA Loader + Info …), the report shows the value that node actually produced **in this run**, taken from ComfyUI's output cache. For that, Collect Metadata has to run after those nodes – connect `output_image` (the final image), then it always runs last. If no run value is available, nothing is guessed – the report says `linked from <node type> #<id>, output <name>`.
- **Models chosen by name** (e.g. RMBG `model = INSPYRENET`): when a node's text / choice value is exactly the name of a model folder (in any folder ComfyUI knows, incl. `extra_model_paths.yaml`), the weight files in that folder are listed and hashed – e.g. `RMBG/INSPYRENET/inspyrenet.safetensors`. ComfyUI's own folders (loras, checkpoints …) are never matched this way; a folder with more than 10 weight files is listed but not hashed. Add a family row such as `*RMBG/INSPYRENET*` to your model_info table for its license.
- Only nodes that actually contribute to an output count as part of the run. **Bypassed, muted and unconnected nodes** are summarised under *Inactive nodes – not part of the run* (counts, plus bypassed loaders with their model file); the full list is in the `.json`.
- **Input files** (images, videos, audio, sequence folders) are listed with SHA256 and **how they are used** – files in the ComfyUI input folder as `<input>/…`. Every loader in the workflow counts, also one that is not connected to an output (*not used*). The use is found by following the graph downstream from the loader (through resize, crop … nodes):

  | Use | Meaning |
  |---|---|
  | `source` | Its pixels go into the result – img2img, inpaint, edit, video input, comp, matte plate. |
  | `guidance` | Steers structure or area – ControlNet image, pose, depth, mask. Its pixels are not in the result. |
  | `reference` | Steers style or likeness – IP-Adapter, CLIP vision, style model, face ID. |
  | `prompt reference` | Read by a prompt writer (LLM / VLM) – it shapes the prompt, it is not in the image. |
  | `preview only` | Only shown in a preview node. |
  | `not used` | Loaded, but not connected to an output – not part of the run. |

  The rights to *every* input that is used matter, also to a prompt reference – declare them in `reference_image_sources`.
- **Prompts written by an LLM / VLM** in the run (e.g. a prompt generator that describes a layout image) are recorded as produced and marked with the node that wrote them. The section **Prompt generation** lists what each writer was given: images (with the number of the input file), instructions and presets, linked texts with the node they came from, settings such as seed and temperature, its model – and, for a chain of writers (e.g. a VLM that describes the image, then a prompt node that rewrites it), each step in order. Running the workflow again writes a new prompt, so the report says *reproducible only with the recorded values* – the same applies to a seed that is not fixed. A model that only feeds such a generator is listed as *VLM – used for: writes the prompt*.
- **Workflow groups** are recorded in the `.json` only (`workflow_outline`): the groups in reading order with the nodes that ran in each – raw material for a breakdown across steps, not part of the printed report.
- **Credentials:** inputs that look like an API key or token are replaced by `REDACTED` in the report and raise a high finding – they are still in the embedded workflow, remove them before sharing. Frontend-only nodes (KJNodes Set/Get, reroutes) are resolved by ComfyUI itself. Subgraph node ids (`12:5`) work.
- **Packages and versions:** the version that is **installed and ran** (pyproject of the package folder; git checkouts add the commit). The package name comes from the node properties in the workflow (`cnr_id` / `aux_id`); if the version stored there differs, the report adds "workflow saved with …".
- **Hashes** are cached in `<ComfyUI user dir>/pertineo_vfx/model_hash_cache.json` (key: path + size + modification time). The first run hashes large models once; later runs are instant. A changed or replaced file is hashed again.
- **Nothing stops the generation:** unreadable files, missing models or a broken `model_info` file become warnings in the report and the console.

### model_info – sources, licenses, trigger words

The nodes never look up or guess licenses. You keep a table with what you have verified, in the format you like:

| Format | Edit with | |
|---|---|---|
| **`model_info.ods`** | LibreOffice Calc | Recommended: keeps bold headers, colours, column widths. |
| `model_info.xlsx` | Excel / Calc | Same, for Excel users. |
| `model_info.csv` | any spreadsheet or text editor | Plain table, no formatting. |
| `model_info.json` | text editor | For scripts. `{"_disclaimer": "…", "models": {"<sha256 or file name>": {…}}}` |

- **Location:** leave `model_info_file` empty to use `<ComfyUI user dir>/pertineo_vfx/model_info.ods` (then `.xlsx`, `.csv`, `.json` – the first one found). **If none exists, an empty `model_info.csv` with just the header row is created there on the first run.** Open it in Calc and use *Save As* → `.ods` if you want formatting. You can also enter any path (relative paths are relative to that folder).
- **Templates** ship with the package: `model_info.example.ods` and `.csv` (empty, with headers and a hint row) and `model_info.example.json` (placeholder entries showing the JSON structure).
- **Layout:** the header row is found automatically (the first row with at least three known column names), so you can put a title, notes or a disclaimer above it. Column order is free; header names are matched loosely (`Base model`, `base_model`, `Trigger words`, `Filename`, `SHA256` …). Only the first sheet is read; formatting is ignored. Rows below the header count as a model only if they have a 64-character SHA256, a file name with an extension or a file pattern (family row, see below) – hint or example rows are skipped. Rows starting with `#` are ignored.
- **Disclaimer:** a row starting with `Disclaimer:` (text in the same cell or the next one) is your "no warranty" note.
- **Trigger words:** comma separated as on Civitai; use `;` only if a single trigger word contains a comma.
- **Spreadsheets:** import CSV columns as **Text** and turn off "detect scientific notation" – otherwise a hash like `12345E6789` may become a number.

Columns / fields per model – all optional, empty fields count as `UNKNOWN / NOT VERIFIED`:

| Field | Meaning | In the report |
|---|---|---|
| `file` | Path as in the report (`loras/SDXL/x.safetensors`). Also used to find the entry when hashing is off. | – |
| `type` | Model type, e.g. `checkpoint`, `lora`, `vae`, `text encoder`, `upscale model` – for your own sorting | JSON |
| `name` | Readable name | model heading |
| `sha256` | Identifies the model (CSV: first column; JSON: the key). Recommended. | – |
| `autov2` | Civitai short hash, to compare with the model page. A mismatch is listed under *To check*. | – |
| `version` | Model version, e.g. `v2.1` | yes |
| `released` | Release / upload date of that version | yes |
| `base_model` | e.g. `SDXL 1.0`, `Flux.1 dev`, `Krea2`. LoRAs / ControlNets whose base model differs from the main model of the run are listed under *To check*. | yes |
| `trigger_words` | List (or comma-separated text) of LoRA keywords – output by LoRA Loader + Info | yes |
| `recommended` | Free text, e.g. `strength 0.6–0.8` | JSON, LoRA info |
| `source` | Where you got it (URL) | yes |
| `license` | License as stated by the author | yes |
| `commercial_use` | `yes` / `no` / `restricted` / `unclear` | yes |
| `checked` | When you last checked the license | yes |
| `separate_license` | `yes` / `no` – you have your own agreement with the author (e.g. a commercial license or written approval). With `yes`, a model whose public license says commercial use `no` / `restricted` is shown as *covered by a separate license* instead of an open point. | yes |
| `license_reference` | Where that agreement is documented: contract or approval number, date | yes |
| `creator` | Author / publisher of the model | yes |
| `attribution` | Credit the license requires, if any – listed as a finding for Production | yes |
| `training_data` | Training data as stated by the author | yes |
| `notes` | Anything else | yes |

- Identify models by **SHA256** (recommended – survives renaming; copy it from the first report) or by `file` (path relative to the model folder, or just the file name). If `sha256` / `autov2` is given and does not match the actual file, the report says so.
- **Disclaimer** (optional): your own "no warranty" note (JSON: `_disclaimer`). It is printed in every report that uses the file. Independently, every report ends with a fixed note that license data comes from the user's own file, is not verified by Pertineo VFX, comes without warranty and is not legal advice.
- **Family rows:** one row can cover a whole model family. Put a pattern with `*` (any text) or `?` (one character) in `file`, e.g. `*minimax_h3*` – it matches every model file whose name or path contains `minimax_h3` (case-insensitive). A row for the exact file (SHA256 / file name) always wins; only the cells it leaves empty are taken from the family row. Per-file fields (name, version, released, hashes, trigger words, recommended) are never inherited. Typical use: license, source and separate license once in the family row, base model and trigger words per file. The report names the family row that was used.
- Models without an entry are marked **`UNKNOWN / NOT VERIFIED`** and listed under *To check*, so you see at once what is still missing.

### Sharing reports and images

- `include_full_paths` is **off** by default: reports contain only file names and sub folders relative to the model folder (`diffusion_models/3D/model.safetensors`), no local paths like `/mnt/…` or your home folder. Turn it on for purely internal records.
- `embed_workflow` writes the workflow into the PNG as the core Save Image node does, and into the `.json` plus a `<name>.workflow.json` that opens directly in ComfyUI (credentials redacted). The workflow contains everything typed into any node – including local paths in other nodes' widgets. For anonymised sharing turn `embed_workflow` off and pass on the `.audit.txt` / `.audit.pdf` / `.audit.json`.
- The report documents what ComfyUI saw. Manual fields (reference images, external software, changes outside ComfyUI) and the Production Context are your statement – fill them in before delivering.

### Parameters

| Node | Parameter | Default | |
|---|---|---|---|
| Collect | `workflow_purpose`, `reference_image_sources`, `external_software`, `changes_outside_comfyui`, `notes` | empty | Manual audit fields. `reference_image_sources` = origin and **rights** of the inputs (not the file name – input files are listed automatically with their SHA256); `external_software` = which programs before / after ComfyUI; `changes_outside_comfyui` = **planned** work on the result after ComfyUI (e.g. comp in Nuke) – work already done belongs to its own record, an edited image that goes back into a workflow appears there as an input with its hash. Write `none` if there is nothing to declare; empty = `UNKNOWN / NOT VERIFIED` (`notes` and `changes_outside_comfyui` are optional – empty stays empty). |
| Collect | `compute_model_hashes` | on | SHA256 + AutoV2 per model file (cached). |
| Collect | `model_info_file` | empty | Your license / source database, see above. |
| Collect | `include_full_paths` | off | Absolute paths in the report – only for internal use. |
| Collect | `source_image`, `output_image`, `fps` | – | Optional, for resolutions; `fps` > 0 adds frames and duration. |
| Collect | `author`, `company` | empty | Who is responsible for the image. Shown in the title (`AUDIT REPORT – Name (Company)`) and header. The footer always names the tool (`Report by Pertineo VFX`). |
| Collect | `production_context` | – | Optional, from *Pertineo Production Context*. Without it the triage is D (indeterminate). |
| Collect | `step`, `step_description` | empty | Optional: which step of the pipeline this workflow is and what it does – the same for every iteration of the step (see *Multi-step work*). Shown in the report header. |
| Collect | `include_author` | on | Off = author and company are left out of the reports (they stay in the node). An embedded workflow still contains all widget values – also turn off `embed_workflow` if the name must not appear anywhere. |
| Save | `output_folder` | empty | Empty = ComfyUI output folder, relative = inside it, absolute allowed. |
| Save | `filename_prefix` | audit | Can be linked. A trailing image extension is removed; `sub/name` writes into a sub folder. |
| Save | `counter_digits` | 3 | `_001`. |
| Save | `format` | png (8 bit) | PNG 8 bit, PNG 16 bit, EXR 32-bit float (converted from sRGB to linear, no embedded workflow; needs OpenEXR). |
| Save | `embed_workflow` | on | PNG: prompt, workflow and audit JSON in the file. `.json`: the workflow that was run (credentials redacted). |
| Save | `write_txt` / `write_json` | on / off | Which sidecar files to write. `write_json` with `embed_workflow` also writes `<name>.workflow.json`. |
| Save | `write_pdf` | off | Also write the report as `.audit.pdf` (A4, thumbnail of the image on page 1, no extra dependency). The PDF uses a standard font that only covers Western European characters: Chinese, Japanese, Cyrillic or emoji (e.g. in a prompt) become `?` and the PDF says so at the top – the `.audit.txt` and `.audit.json` keep the complete text. |
| Save | – | – | The report always contains the **SHA256 of the saved image** (not inside the PNG itself – a file cannot contain its own hash). |

Outputs of Save: `saved_basename` (name without extension, one per line for batches) and `saved_paths` (all written files).

Note: Collect Metadata runs on every queue (the graph and model files are invisible to ComfyUI's cache), so every run writes a new set of files.

---

## Development note

These nodes were developed with AI assistance (Claude by Anthropic). Concept, VFX requirements, testing in production pipelines and maintenance are by Julia Kietzmann.
