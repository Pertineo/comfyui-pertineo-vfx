# Changelog

All notable changes to **Pertineo VFX for ComfyUI** (`comfyui-pertineo-vfx`).
Versions follow `major.minor.patch`: patch = bug fix, minor = new nodes / options (backwards compatible).

## 1.9.0 – 2026-11-24

### Added
- **Pertineo Flat Background Key** (Matting): keys a plain, flat background without a model – for generated
  illustrations, stickers and emotes on a grey background. Background colours are sampled along the border, only
  background connected to the border is removed (flood fill), so confetti, sparkles and neon backdrop shapes survive
  where segmentation models drop them. Soft edge band with despill; `tolerance`, `softness`, `denoise` (median for the
  decision only, for noisy video frames), optional `edge_band`, `seed_bottom`. `mode` "global": difference key over
  the whole image, so background enclosed by outlines (inside a neon heart, ring or square) is removed too, with an
  optional `protect_mask` that keeps grey parts of a subject opaque. Outputs `rgba`, `matte` and `rgb_despilled`.
- **Pertineo Transform & Over** (Matting): 2D transform (translate in px from the canvas centre, scale, rotate
  counter-clockwise around the layer centre) plus compositing onto a canvas – like Transform + Merge in Nuke.
  `operation` with layer modes as in Photoshop / Krita (over, under, plus, screen, multiply, max, min, difference – the
  formula acts only where the layer has alpha), then `opacity`. Optional `target_mask`: the visible part of the layer
  is fitted into the bounding box of a mask drawn on the canvas (`target_fit` fit inside / fill / keep size), translate,
  scale and rotate act on top. Layer alpha from an RGBA image or a `layer_alpha` mask (1 = opaque); without a canvas
  the layer lands on a transparent canvas. Outputs `rgba`, `rgb` (premultiplied) and `alpha`.

## 1.8.2 – 2026-11-19

### Added
- **Audit External Step – external AI:** new optional inputs `external_ai` (not declared / no / yes) and
  `external_ai_tools` (which AI, from whom, what for – e.g. "Claude Opus 5.5 (Anthropic) – prompt drafted, edited by
  …"). Works in both modes; with *amend report* it can be added to existing reports. The Audit Chain shows the
  declaration next to the prompts (audit, breakdown, overview, .txt) and lists it in the checklist for every step
  with prompts.
- **Audit External Step – `fps`:** optional frame rate for a video / image sequence that does not carry one (an EXR
  sequence has none).

### Fixed
- **Audit Chain – video duration and frame rate:** read from the video file itself (PyAV, or ffprobe if present)
  when the report does not have them – external steps (Resolve / Natron renders) and older reports; for an image
  sequence from its frame count and the declared `fps`. Shown in the audit, breakdown, overview, outputs table and
  checklist, with where the value comes from.

## 1.8.1 – 2026-11-19

### Fixed
- **Audit Chain – image sequences as an intermediate step:** a step that loads a sequence (folder) was not linked to
  the step that wrote it, because folder inputs had no SHA256. The chain now links a sequence through the hashes of
  its frames (the report that wrote it lists every frame): for older reports it finds the folder and hashes its
  first and middle frame (cached); if the folder is gone but its name matches a written sequence, it is shown as a
  gap with that hint. Sequence inputs are shown as `name/ (n frames)`.
- **Audit External Step – image sequences:** `file` and `source_files` take a sequence – its folder or a pattern
  (`name.####.exr`, `name.%04d.exr`). A sequence made outside ComfyUI (Nuke / Natron render) gets its report next to
  the folder with the SHA256 of every frame; a source sequence is linked through its first, middle and last frame.
- **Audit Chain:** `final` can be a sequence (its folder, a pattern or any frame); sequences show their frame range
  (`frames 1001–1240 (240)`, missing frames counted) in the audit, breakdown and .txt; the chain folder goes next to
  the sequence folder, never into it.
- **Audit External Step:** a path in `source_files` that got a line break pasted into it is joined again instead of
  failing with "source file not found".
- **Collect Metadata:** folder / sequence inputs now record the SHA256 of their first, middle and last frame
  (`frame_sha256`), so new reports link without looking for the folder.

## 1.8.0 – 2026-11-19

### Added
New group **Seam Repair** (*Pertineo/Seam Repair*): find and repair the joins of chained generations (extend runs,
upscale chunks) directly on the image sequence. Every repair writes a new, complete sequence in the source format;
the source is never changed.
- **Pertineo Seam Detect:** finds one-frame jumps, speed / direction changes, sharpness steps and duplicate frames
  (optical flow at low resolution, reads the files itself). Sharpness steps are compared with the local level of the
  shot, with a minimum step (`min_quality`, default 8 %). Graph coloured by kind, report incl. the strongest
  frames below `sensitivity`, `seams` list for the repair nodes.
- **Pertineo Seam Stabilize:** smooths the camera path around each seam (`seams` ± `window`, or ranges `a-b`) –
  `position`, `rotation`, `scale`, `perspective` separately (`strength`, `smoothing`) – and applies only the
  difference as one bicubic warp at full resolution, like Tracker › smooth › Stabilize in Nuke. Anchor frames and
  everything outside the windows stay bit for bit; HDR values are kept. `border`: extend edges / black / auto scale
  to fill. `morph` (experimental): local smoothing. `detail_seams`: sharpness after a seam matched band by band to the
  frames before it (`detail_strength`, `detail_frames`, `detail_max_gain`); `detail_mode` *deflicker (whole
  sequence)* brings the sharpness of every frame to its smoothed course over time (`deflicker_window`) – for sharpness
  that pulses through a chunked / interpolated shot. Unchanged frames as hard links or copies,
  `.sha256`, `.workflow.json`, `<name>.seam_report.txt` (every jump before → after), chart on the node. Optional
  `output_name`.
- **Pertineo Seam Interpolate:** replaces `radius` frames on each side of a seam by in-betweens from FILM / RIFE
  (ComfyUI's Load Frame Interpolation Model) – for short jerks and duplicate frames.
- **Pertineo Seam Window** + **Pertineo Seam Write:** regenerate across a seam with a video model – window with
  bridge + context frames (8n+1), temporal inpaint mask, `seam_index` counting up per run; the result is written
  back into a complete copy of the sequence with a crossfade (`feather`).
- **Pertineo Overlap Blend:** joins sections saved as separate sequences with overlapping frame numbers –
  `flow (morph)` (no double image), `cross-dissolve` or `hard cut`; `blend_frames` centred in the overlap, `curve`.

- **Pertineo Audit Chain** (*Pertineo/Audit*): one breakdown for a whole job. Starts from the final file (or its
  `.audit.json`) and walks back through all audit reports in `search_folders` by SHA256 – the output of one step is
  the input of the next. Writes `<name>_chain/` with `<name>.chain_v001.txt / .json / .pdf` (`if_exists`: new
  version / overwrite). The PDF shows the final result, the strictest triage as a badge and the chain as a node
  graph of small pictures (sources at the top, parallel branches side by side, merging into the final step), then every step with its picture (image, middle frame of a video / sequence, waveform of a sound). Every step with
  `step` / `step_description`, models and licenses, inputs and their origin, triage and reproducibility; the
  strictest triage of the chain; models across the chain; outside sources (inputs not made in an audited step);
  gaps (a file changed outside ComfyUI – shown with a name hint, never as a verified link); iterations that were not
  used; open points. Per step the full disclosure (environment, node packages, APIs, models with role, file, SHA256,
  source, license and commercial use, reference sources, prompts / negative prompts, seed, sampler / scheduler, steps,
  CFG, denoise, resolutions, duration / fps, external software, changes outside ComfyUI) – anything not established
  reads UNKNOWN / NOT VERIFIED; steps without generation say *not applicable*. `pdf_content`: audit (complete record), breakdown (overview) or both as separate files; `pdf_prompts`: shortened or full; `pdf_assessment`: with or without triage (context, approvals, findings, principles); `write_overview`: an extra neutral overview without grades and licenses; `title`: own heading for the PDFs; `audit_layout`: by topic (the whole chain per subject: context, approvals, findings, principles matrix, one models & licenses table, inputs & provenance, environment, generation settings, prompts, outputs) or by step. Per step a line "Not used" (LoRA, ControlNet, IP-Adapter, upscaler, VLM) states what a step did not use. An input whose size an older report did not record gets the size of the linked step's output (same SHA256 = same file). The PDF and the .txt end with the triage grades A–X (the chain's grade marked). External Step reads the pixel size and the camera data of photos – camera, lens, capture time, exposure, f-number, ISO – from camera raws (RW2, CR2, NEF, ARW, DNG, ORF …) and from the EXIF of JPEG / TIFF; the chain shows the camera original (a raw or a photo with camera data named as source of a declared step) as a step of its own – "photo", with camera symbol and camera line. Sound outputs show format, sample rate, channels and length instead of a resolution. The legend explains the grey "-" (no grade). Steps are numbered from the start of the chain (longest branch first, each branch in one run, final step last); a camera original shows the JPEG preview embedded in the raw. Inputs without a report (outside sources, gaps) show their picture in the graph when the file is found (where it was loaded from, the ComfyUI input folder, the search folders). The disclosure checklist over the
  whole chain is a file of its own (`<name>.chain_v001.checklist.txt` / `.pdf`, incomplete items first). Reads every report
  from 1.4.0 on, also Save Media outputs (video, sequences, audio); by default also searches the ComfyUI input folder.
- **Audit Chain – older reports:** values an older report did not extract but that are plainly in the workflow it
  carries (`comfyui_workflow`, from 1.4.1 on) are read from there and marked "from the recorded workflow": the tile
  size of Ultimate SD Upscale, the CFG of a sampler, "no CFG" for a BasicGuider, the generation size where the latent comes from a node with a constant size or a loaded image of known size. Reports from 1.4.0 (no workflow in the report): read from the workflow ComfyUI embedded in the saved PNG. When the sampler's output is decoded and saved without resizing, the generation size is the size of the saved image (marked as such).
- **Pertineo Audit External Step** (*Pertineo/Audit*): declares work outside ComfyUI. *external step* writes
  `<name>.audit.json` next to a photo or an edited file (SHA256 of the file and its source files, software, changes,
  origin and rights; optional `.txt` / `.pdf` with a picture of the file) – the chain links it as a declared step instead of a gap / outside source. *amend report* adds
  missing declarations and unrecorded input files (e.g. the music of an older video report) to an existing report as `<report>.amend.json` (the report is not changed; shown as
  "added later"). Files a declared step was made from that no audited step wrote (a raw photo, a .kra / .psd / .nk
  project file) count as documented by the declaration – grey boxes in the graph, not outside sources or gaps.

### Changed
- **Collect Metadata – sampling:** with SamplerCustomAdvanced and a BasicGuider the report says "cfg none (BasicGuider –
  no CFG)" instead of leaving CFG out.
- **Collect Metadata – resolution:** tiled upscalers (Ultimate SD Upscale) also record the tile size.
- **Collect Metadata – input files:** loaders that keep the file in a JSON state widget (e.g. Pixaroma Load Audio)
  are now listed under input files and hashed, so a music file links its video step to the music step.
- **Save Image + Metadata:** `output_folder`, `filename_prefix` and `counter_digits` say in their placeholder /
  tooltip that they are ignored when `output_name` is connected.

## 1.7.0 – 2026-11-08

### Added
- **Pertineo Frames from Media** (*Pertineo/IO*): frame count for the video model taken from the length of an
  `images` batch, a `video` (core `VIDEO` type, e.g. ComfyUI's Load Video) or an `audio` track – e.g. a music track
  decides how long the generated video is. Audio / video: duration × `fps`, rounded up so the whole sound is covered;
  images: batch size. Same length rules as Frames for Model (LTX 8n+1, Wan 4n+1, MiniMax H3 17n+5, custom), `rounding`
  *up* by default, `source` picks the input when several are connected (auto = images > video > audio), optional
  `max_length` (0 = no limit). Outputs `length`, `original_length`, `difference`, `seconds`, `fps`, `first_frame`,
  `last_frame`.

## 1.6.1 – 2026-11-08

### Fixed
- **Save Media – MP3:** the workflow could not be loaded by dragging the MP3 into ComfyUI. The tags are now written
  as ID3v2.4 (UTF-8), like ComfyUI's own MP3 saver; with ID3v2.3 a workflow with non-ASCII characters was stored as
  UTF-16, which the frontend does not read. The `audio_format` tooltip now says which formats carry the workflow
  (FLAC, MP3 – not WAV).

## 1.6.0 – 2026-11-08

### Added
- **Pertineo Save Media – sound as its own file:** the `audio` input is now also written as `<name>_v003.wav` /
  `.flac` next to the video (new options `audio_write`, default on, and `audio_format`, right after `video_audio`).
  Formats: WAV 24 bit (default), WAV 32-bit float (keeps peaks above 0 dBFS, as audio models often produce them), WAV 16 bit, FLAC 24 / 16 bit (lossless, needs ffmpeg; carries the
  workflow when `meta_embed_workflow` is on), MP3 320 kbit/s as a review copy to send around (lossy, a few ms of
  encoder padding – not for delivery or sync; carries the workflow in ID3 tags). WAV needs no extra dependency.
  - **Audio only:** Save Media now works without images – e.g. for music or speech generation. The file is written
    in full length; the player on the node shows the waveform with the sound, and the audit PDF uses the waveform
    as its thumbnail.
  - With images connected the file has exactly their length at `video_fps` (in sync with the frames and the video,
    first sample = first frame) – the report notes the original length when it was cut or padded.
  - The audio file is part of the version (*next free* counts it), the `.sha256` list and the audit report (format,
    sample rate, channels, duration, peak level in dBFS, and how many samples were clipped by an integer format).
  - The silent track of `video_audio` *always* is never written as a file.
- **Output Name:** the preview of the file names lists the audio file.
- **Collect Metadata – audio:** new optional input `output_audio` (at the end) and output `audio` (passed through,
  like `image`). Connect the generated sound there in audio-only workflows: the audit then runs after the
  generation, and the report shows *Final audio* (duration, sample rate, channels). Audio latents (e.g.
  EmptyAceStepLatentAudio: length in seconds) and the `tags` / `lyrics` of ACE-Step are recorded; the workflow type
  reads *text-to-audio* / *audio-to-audio*. For sound only, the image lines (source image, generated at) are left
  out when they carry nothing.
- **Collect Metadata – source audio:** new optional input `source_audio` (at the end), the audio counterpart of
  `source_image` – for sound that goes into a workflow (audio track for a video model, lip-sync reference …). The
  report shows *Source audio* (duration, sample rate, channels) and a note when its length differs from the video by
  more than one frame.
- **Collect Metadata – music models:** MiniMax Music 3 is read as well: its `caption` (style prompt) next to the
  lyrics, and the generation settings of music text encoders (seed, duration, cfg_scale, top_k) under *Other
  settings*. *Generated at* shows the audio length. For music the workflow type reads *text-to-audio* only (no
  *voice / lip-sync*).
- **Report – Save Media output:** only the settings of what was actually written are listed (no sequence or video
  settings for a music file; workflow embedding only where the format carries it). Reproducibility notes say
  "this output" instead of "this image".
- **Collect Metadata – switches:** with ComfyUI's If/Else Switch only the chosen branch runs. The other branch no
  longer counts as part of the run (no settings, models or nodes from it in the report); it is listed under
  *Inactive nodes* as "not run – the switch chose the other branch". Frontend-only widgets such as `video-preview`
  are left out of the node settings.

### Breaking
- **Save Media:** `audio_write` and `audio_format` sit between `video_audio` and `if_exists`. ComfyUI stores widget
  values by position, so in workflows saved with 1.5.0 the values from `if_exists` on are shifted – replace Save Media
  there with a new one (or check every value). The template `io_save_media_with_output_name` is updated.

### Changed
- **Save Media** `preview` and **Load Image Sequence** `preview_type`: the choice *video* is now called *player* (it
  also plays sound only). Workflows saved with *video* keep working – the old value is still accepted.
- The audio player shows the waveform with a running playhead, a time ruler and peaks above 0 dBFS in red.

## 1.5.0 – 2026-11-04

### Added
- **Pertineo Save Media:** saves an image sequence, a mask sequence and videos in one go, all with the same name
  and version. The settings are grouped by name – `seq_…` (sequences), `mask_…`, `video_…`, `meta_…` (side files);
  rarely changed ones are marked *advanced* (hidden by default in frontends that support it). Folders are created automatically – the sequence folder has the name of the video and sits right
  next to it (`shot010_comp_v003.mov` + `shot010_comp_v003/shot010_comp_v003.1001.png`), the mask goes to
  `shot010_comp_v003_mask/` (and `_mask.mov`).
  - Sequences: PNG 8/16 bit (default PNG 16 bit), TIFF 8/16/32-bit float, EXR half / float, JPG. Lossless
    compression *balanced* / *fast* / *small*. Frames are written in parallel on several cores.
  - Video through ffmpeg: *preview* (H.264 8 bit), *review* (H.265 10 bit), ProRes 422 HQ, ProRes 4444 (keeps the
    alpha of RGBA images). 16-bit frames are streamed to ffmpeg, so 10-bit codecs get real 10-bit values; Rec.709
    tags; NVENC first where available, then the software encoder. The mask can be written as a video as well.
  - Optional `audio` input: muxed into the image video (24-bit PCM in .mov, AAC 320 kbit/s in .mp4), cut or padded
    with silence to the exact video length; mask videos stay silent. `video_audio` *always* writes a silent stereo
    track (48 kHz) when nothing is connected – a base track for editing.
  - Alpha, separately for sequence and video: `seq_alpha` = *straight* (default – full RGB + separate
    alpha), *premultiplied* (EXR in linear light) or *auto* (EXR premultiplied, PNG / TIFF straight); `video_alpha` = *straight* / *premultiplied* (ProRes 4444); `seq_input_premultiplied` for RGB that is already premultiplied; `seq_alpha_channel` = RGB or RGBA:
    *from mask* (default – the connected mask becomes the alpha of the image sequence and ProRes 4444, white =
    opaque, not inverted; without a mask like *from image*), *from image* (RGBA stays RGBA) or *none* (always RGB). `video_of` *image + mask (2 videos)* writes
    the mask as a separate grey video, independent of the alpha.
  - `preview`: a player on the node (small H.264 copy in ComfyUI's temp folder, max. 540 px high, with audio – shown
    the same way as ComfyUI's Save Video), a still frame, or off.
  - Versions: *next free* (one more than the highest version of this name in the folder and its date folders,
    counting every output, so all outputs of a run share the number), *fixed*, *off*; `output_name` input from Output Name.
  - Folder, name (`filename` template with `{name}` from a loader), version and date folder (YYYY-MM-DD, YYYYMMDD,
    YYMMDD) are set in **Output Name**; without it Save Media writes `<output>/render_v###`.
  - Template workflow `io_save_media_with_output_name` (Browse Templates): loader, Output Name and Save Media
    ready-wired.
  - `<name>.sha256` with the SHA256 of every frame and video (`sha256sum -c` compatible), `<name>.workflow.json`.
  - `meta_embed_workflow`: workflow and prompt in the video's metadata (mov / mp4, credentials redacted, like Video
    Helper Suite), any size.
  - With Collect Metadata connected: one `.audit.txt` / `.audit.json` / `.audit.pdf` for the whole output (not one
    per frame); the report lists every output and the checksum file, the .json carries the full SHA256 list.
  - `seq_clamp` off keeps values above 1 in EXR and TIFF 32-bit float (HDR); `seq_exr_to_linear` as in Save Image + Metadata.
- **Pertineo Output Name:** folder, name and version in one place. Shows the resulting file names on the node; to check
  them before rendering, run only this node (*Queue Selected Output Nodes*). The `preview` output carries the text.
  A version already in the name is counted up in place (`version_in_name`: `sh010_comp_v01` → `sh010_comp_v02`,
  digits and spelling kept); *append* adds `_v001` instead. A `suffix` field adds e.g. `upscaled`, `edit`, `48fps`
  (`version_mode` *off* = no version). Names are made pipeline-safe (`ä` → `ae`, `ß` → `ss`,
  accents dropped, spaces / brackets / other characters → `_`: `clip 002 (1)_edit` → `clip_002_1_edit`). One Output Name can feed several
  Save Media, which then share name and version; a Save Media that writes only the mask names its companion files
  (.sha256, .workflow.json, .audit.*) after the mask.
- **Pertineo Load Video:** MOV / MP4 / MXF / MKV … through ffmpeg in full bit depth (10 / 12 bit keep their
  precision), ProRes 4444 alpha as mask, exact frame range by frame index (`first_frame`, `frame_count`,
  `every_nth`), color matrix and range from the file (untagged HD = Rec.709), no scaling. Video from the input folder
  (with upload) or any `path`. Outputs `frame_count`, `fps`, `folder`, `folder_root`, `name`, width, height and `audio` – the sound of exactly
  the loaded range (original sample rate / channels, float; silence of the same length without an audio track).
  `frame_count` = output frames, also with `every_nth`. Frames go straight into one batch.
- **Pertineo Fit Frames to Model:** brings an image batch, its mask and audio to a valid model length (LTX 8n+1,
  Wan 4n+1, MiniMax H3 17n+5, custom) – cut at the end / start, or extended by hold last frame, hold first frame,
  bounce or loop (audio: silence, looped with loop). Outputs `length`, `original_length`, `difference`.
- **Pertineo Compare** (new category *Pertineo/Review*): A/B comparison rendered as an image batch – side by side,
  stacked, wipe, difference (heatmap / colour, gain), matte check (red / green overlay, checkerboard cut-out, matte
  only), with labels and frame-number burn-in. Optional `matte` input; shorter input holds, B is fitted to A.
- **Pertineo Preview Frame** (*Pertineo/Review*): one frame of an image / mask batch large on the node – middle,
  first, last or by index – as image, mask, side by side, red overlay or checkerboard cut-out, with frame number.
  Its outputs carry only that one frame – a side branch for viewing, not part of the chain.
- **Loader + Info nodes** (new category *Pertineo/Loaders*): Load Checkpoint / Diffusion Model / VAE / Text Encoder /
  Dual Text Encoder / ControlNet / Upscaler + Info. Each loads with ComfyUI's own loader – inputs and loading come
  from the core node at run time, so new ComfyUI options appear without an update – and outputs `name`,
  `base_model`, `trigger_words`, `recommended`, `license` and `info` from the model_info file.
- **Pertineo Load Image:** one image in full precision (16-bit PNG / TIFF, EXR) with upload or from any `path`;
  `folder`, `folder_root`, `name`, width and height outputs; mask from alpha (inverted like Load Image, or as
  stored) or a color channel.
- **Load Image Sequence:** new outputs **`folder_root`** and **`name`** after `folder` (the first five outputs are
  unchanged, so 1.4.x links keep working). `name` = the sequence name without frame number and extension, for
  Output Name. `folder_root` = the folder *above* the sequence folder (and above a date folder like `2026-11-06`) –
  connect it to Output Name's `output_folder` and the next version is written next to the loaded one
  (`renders/sh010_comp_v02/`) instead of inside it (`renders/sh010_comp_v01/sh010_comp_v02/`). It only steps out
  of the frame folder when that folder is named like the sequence or carries a version (`sh010_comp_v01/`).
  Load Video and Load Image have the same `folder` / `folder_root` outputs (the file's folder; above it only for a
  date folder). Files in ComfyUI's input folder (uploads) give the ComfyUI output folder as `folder_root` – renders
  never land in the input folder.

### Changed
- **Fewer fields at first sight (Nodes 2.0 view):** rarely changed settings are marked *advanced* and sit behind
  *Show advanced inputs* – e.g. `missing_frames`, `every_nth`, `frame_padding`, the custom model steps, ViTMatte
  `overlap` / `flip_tta` / `clamp_known` / `quantize_trimap` / `custom_model`, Trimap inversions, `model_info_file`
  / `lookup_by_hash` on the Loader + Info nodes, Collect Metadata `compute_model_hashes` / `include_full_paths` /
  `include_author`. Only the display changes: values, positions and old workflows stay the same; the classic view
  still shows every field.
- **Load Image Sequence: labelled preview** – the node preview shows which frame it is and which range was loaded
  (`1122 (middle) · loaded 1001-1243 (243 frames)`); pasting one frame of a sequence loads the whole sequence.
  New optional `preview_type` (last, so 1.4.x workflows are unchanged): *still frame* (default) or *video* – a
  player with a small H.264 copy of the loaded range (max. 540 px high, temp folder) at `preview_fps`.
- **`exr_to_srgb` tooltips** (Load Image Sequence, Load Image, ViTMatte Tiled (Sequence)): state that only .exr
  files are affected, and what to do with EXRs that were saved with sRGB values (they look flat – turn it off).
- **Save Image + Metadata: optional `output_name` input** (appended last – existing workflows unchanged). With
  Pertineo Output Name connected, folder, name, version and date folder come from there: one image ->
  `<name>_v003.png`, a batch -> `<name>_v003_01.png`, `_02` …; an existing name is never overwritten (clear error).
  Output Name's *next free* also counts these batch files.
- **Model Info (…) nodes are deprecated:** the Loader + Info nodes replace them. They are hidden in the node library;
  existing workflows keep working (ComfyUI's setting for deprecated nodes shows them again).
- **LoRA Loader + Info** moved to the category *Pertineo/Loaders* (category only – workflows are unchanged).
- **Save Matte Sequence writes frames in parallel** on several cores and prints one summary line instead of one
  line per frame. Files and names are unchanged.
- **Load Image Sequence needs half the RAM while loading:** frames go straight into one batch instead of a list that
  was copied into the batch at the end. Output unchanged.

## 1.4.3 – 2026-10-27

### Added
- **Collect Metadata passes the image through:** new output **`image`** (appended last – existing links to
  `metadata_text` / `metadata_json` are unchanged) carries `output_image` unchanged. Connect it to Save Image +
  Metadata, so one node feeds both image and metadata and the image does not have to be wired twice. Empty when
  `output_image` is not connected. Collect Metadata runs on every queue – put it directly before Save, since nodes
  after it run again on every queue as well.

### Changed
- Input use follows an image through Collect Metadata's `image` output, so an input that reaches Save only via the
  pass-through is still listed as *source*.

### Fixed
- **Input use through crop nodes with a preview:** an output node that also passes the image on (e.g. PixaromaCrop)
  is now followed instead of ending the trace, so the report names the node that really uses the image (e.g.
  `TextEncodeQwenImage21`). Uncrop / stitch nodes that paste a result back into the image count as *source*.
- **Workflow type of edit workflows:** an empty latent with an image encoded into the conditioning (Qwen Image Edit,
  Kontext, ReferenceLatent) is now reported as *image edit (image in the conditioning)* instead of *text-to-image*.
- **Ultimate SD Upscale and similar tiled samplers:** no longer reported as "Latent: not connected". The report now
  says *image-based (samples tiles of the input image)* with the size of the result from this run.

## 1.4.2 – 2026-10-27

### Fixed
- **Models chosen by name were missing** (e.g. RMBG: `model = INSPYRENET`, files in `models/RMBG/INSPYRENET/`):
  the audit only recognised inputs that point to a model file. A text / choice value that is exactly the name of a
  model folder (in any model folder ComfyUI knows, incl. `extra_model_paths.yaml`, and one level below each models
  root) now counts as a model: its weight files are listed and hashed (role *Segmentation / matting model* for
  RMBG, BiRefNet, BEN …) and matched against model_info by hash or file pattern. ComfyUI's own folders (loras,
  checkpoints …) are never matched, so a value like `flux` cannot pull in a LoRA sub folder; a folder with more
  than 10 weight files is listed but not hashed.
- **PDF thumbnail of an image with alpha was black** where the image is transparent: it is now shown over a grey
  checkerboard (half-transparent areas stay visible). The saved PNG / EXR keeps its alpha as before.
- An empty manual field (e.g. *Reference images*) reads `UNKNOWN / NOT VERIFIED` instead of
  `UNKNOWN / NOT VERIFIED – not provided` – one label, the finding "Not filled in" already says the rest.
- An input that goes through a background-removal node is listed as *source (RMBG)* instead of
  *source (PertineoSaveImageMetadata)*.

## 1.4.1 – 2026-10-26

### Fixed
- **Positive prompt shown as negative prompt:** an encoder with a positive and a negative text field that feeds
  both sampler inputs (e.g. `TextEncodeQwenImage21`: `prompt` + `negative_prompt`, outputs *positive* /
  *negative*) showed both texts under both labels. Each side now shows only its own text, chosen by the output
  the link comes from.
- **Input wrongly listed as *preview only*:** when a preview node passes the image on (newer ComfyUI:
  `PreviewImage` has an `images` output), the audit stopped at the preview. It now follows the image further, so
  an image that reaches the model through a preview node is listed as *source* (or guidance / reference …).
- **Latent size UNKNOWN** when the latent is made by a node itself (e.g. the `latent` output of
  `TextEncodeQwenImage21`): the size is now read from the latent produced in this run and multiplied by the scale
  factor of the VAE that decodes it. If the factor cannot be read, the latent size is shown and the pixel size
  stays UNKNOWN – nothing is guessed.
- **Source image "not connected"** although inputs went into the result: the line now names the input files used as
  *source*, one per line. Connecting `source_image` to Collect Metadata is still optional.
- **Seed control "fixed" although rgthree Seed was set to random (-1):** the frontend stores the rolled seed in the
  workflow, the setting itself only in the named widget value. The setting is now read from there, so a random seed
  shows as *randomize* and the run as *reproducible only with the recorded values*.
- **Input location:** an input folder set with `--input-directory` is shown as *custom ComfyUI input folder*, an
  `input` folder that is a link to another drive as *ComfyUI input folder (linked to another location)*.
- Multi-image nodes: *Used as* names the input an image reaches (e.g. `source (TextEncodeQwenImage21 · image_1)`),
  and *Source image* lists the files in that order (`P1025544.png → image_1`) – which image is the base of an edit is up to the prompt, the
  report does not guess it.

### Added
- Every input image is listed with its **size** (read from the file header).
- INPUT FILES summary reads `2 × source · 1 × preview only`.
- **`<image>.workflow.json`** next to the report: the workflow that was run, credentials redacted – opens directly
  in ComfyUI (drag and drop). Written with `write_json` and `embed_workflow` on.

### Changed
- **Report files are named `<image>.audit.txt` / `.audit.json` / `.audit.pdf`** (before: `.txt` / `.json` / `.pdf`),
  so they stand out next to the image and the `.workflow.json`. The counter also skips numbers used by the old names.
- The **`.audit.txt` is complete:** every inactive node is listed by name, prompt texts are never shortened. The
  **PDF** lists up to five inactive nodes (loaders with model files always) and shortens texts over 512 words; when
  it shortens anything, its header says so and names the `.audit.txt`.
- The `.json` now carries the **workflow that was run** (`comfyui_workflow`: UI workflow and API prompt), with
  credentials redacted – the report and the graph it describes stay together, also without the PNG (needed for
  the audit chain), with the name and SHA256 of the `.workflow.json`. Follows `embed_workflow`: off = no workflow in
  the `.json` and no `.workflow.json`. Not in the `.txt` / `.pdf`.

## 1.4.0 – 2026-10-25

### Added
- **Every input file is listed with how it is used:** *source* (its pixels go into the result), *guidance*
  (ControlNet image, pose, depth, mask), *reference* (IP-Adapter, CLIP vision, style model, face ID), *prompt
  reference* (read by an LLM / VLM prompt writer – it shapes the prompt, it is not in the image), *preview only*,
  or *not used* (loaded, but not connected to an output). The section starts with a one-line summary; the legend
  explains each use. An image that only feeds a prompt writer is therefore no longer a bare "image" without context.
- New report section **PROMPT GENERATION**: for every LLM / VLM / prompt node that writes a prompt, what it was
  given in this run – images (traced back to the input file and its number), instructions, presets, linked texts
  (with the node they came from), settings such as seed and temperature, its model, and what an intermediate
  writer wrote. Chains of writers (e.g. QwenVL → PixaromaAIPrompt) are listed in order. Credentials are redacted.
  Texts longer than 512 words are shortened in the `.txt` / `.pdf`; the `.json` has them in full.
- Collect Metadata: optional inputs **`step`** and **`step_description`** (at the end, existing workflows are
  unchanged) – which step of the pipeline this workflow is, the same for every iteration of that step. Shown in the
  report header.
- The `.json` records the groups of the workflow (`workflow_outline`) with the nodes that ran in each – raw
  material for a later breakdown across steps. Not printed in the `.txt` / `.pdf`.

### Changed
- Prompt writers are recognised by more node names (QwenVL, LLaVA, MiniCPM, Moondream, InternVL, Molmo, Janus,
  BLIP, taggers / interrogators). A VLM node that loads its model itself is listed as *VLM – used for: writes
  the prompt – <that node>*.
- "Commercial use: OK" only mentions separate licenses when a model actually needs one
  ("OK – all models allow it (1 through a separate license)").
- The models section no longer prints the file name of the license table, only that the license data was
  provided by the user (the `.json` still records the file name).
- "Generated in this run (…)" names the node that actually produced the prompt, also when display or reroute
  nodes sit in between.

## 1.3.0 – 2026-10-25

### Added
- Save Image + Metadata writes the **SHA256 of the saved image** into `.txt` / `.json` / `.pdf`. A later workflow
  that loads the image lists the same hash under input files, which links multi-step work.
- Production Context: tooltips for every setting; evidence fields (input rights, talent consent, union approval,
  studio approval, legal approval) now offer `unknown / yes / no / pending / not applicable`, default `unknown`.
  Existing workflows keep their values.
- Studio and legal approval now count in the assessment: a declared written studio / client approval is noted at
  the written-approval triggers and next to grade C; legal clearance softens third-party and trademark findings.
- Trademarks / brands `yes` or `unknown` is a finding of its own; for published material without legal
  clearance it is a written-approval point (C).
- The triage box lists each point that needs written approval as *covered* (and by what) or *OPEN*, so the
  reason for grade C is visible at a glance.
- Intermediate steps (`internal production asset` with final result `yes`) get a note to audit the final step
  as well instead of a contradiction.
- Every report states the date of the rule set ("Rules as of 2026-10-25").
- **Model licenses count in the grade**, weighted by whether the result is published: a license that does not
  allow commercial use (without a separate license) in published material is a critical *license conflict*;
  an unknown license for published material is a written-approval trigger (C). The triage box shows a one-line
  license summary.
- "Commercial use" summary of the models – OK / CHECK TERMS / NOT PERMITTED / UNKNOWN / NOT VERIFIED (worst
  case wins) – also without a Production Context, as it depends on the model licenses only.
- New grade **X – BLOCKED** (scale A, B, C, D, X – D means "not assessable"): a critical finding means the use as declared is not permitted, and an approval
  cannot fix it. Critical always means X.
- README: design principle (simple, stable, record before appearance), every Production Context setting with its
  effect on the assessment, multi-step work, and what the assessment is based on (with sources and date).

### Changed
- Everything not known is shown as **`UNKNOWN / NOT VERIFIED`** instead of `UNKNOWN`. JSON values for scripts
  are unchanged (`"unknown"`).
- **Without a Production Context there is no triage:** the report says "Triage: not assessed – no Production
  Context connected" and leaves out the triage, production context and guiding principles sections (JSON:
  `triage.grade = null`, `principles = []`). Grade D now only means: context connected, but purpose and final
  result both unknown.
- Guiding principles are printed as principle + status on two lines.
- A credential found in the workflow is now a *high* finding (B) instead of critical – it endangers sharing,
  not the permission to use the image, and is fixed by removing it.
- The report explains the two scales: severity rates a single finding, the grade says what has to happen next.

### Fixed
- Prompts written in the run by an LLM / VLM node (e.g. a prompt generator that looks at a layout image) are
  marked with the node that wrote them, and reproducibility says so: running the workflow again writes a new
  prompt, the recorded prompt reproduces the image ("reproducible only with the recorded values"). A
  non-fixed seed control is treated the same way. The reproducibility notes are listed in the report.
- A model that only feeds a prompt generator is shown as VLM with "Used for: writes the prompt – …" instead of
  as a text encoder.
- Input files list which nodes they feed (e.g. the prompt generator).
- A negative conditioning made with ConditioningZeroOut is shown as "none – conditioning zeroed out" instead of
  repeating the positive prompt.
- Latent size from size nodes that output width / height (e.g. Pixaroma Sizes) is taken from the values they
  produced in the run.
- Seed control: a sampler whose seed input is linked no longer reports its own (unused) control widget; Seed
  (rgthree) is read correctly (-1 = randomize, other values = fixed).
- Output and "other settings" are listed one setting per line instead of one long line.
- PDF: lines wider than the page (long URLs, paths) are wrapped instead of cut off.
- PDF: copying / selecting text matches what is shown (explicit Courier glyph widths, every text column placed
  at its exact position, label and value joined by a light dot leader so viewers do not split them into
  separate columns – the label column is wide enough everywhere for that); a section heading is
  never left alone at the bottom of a page.
- The manual field `changes_outside_comfyui` is shown as "Planned work outside ComfyUI": work done before is
  an input of the workflow, work done later needs its own record. It no longer counts as "not filled in".
- Optional fields (notes, planned work) stay empty instead of UNKNOWN; "UNKNOWN / NOT VERIFIED" no longer
  repeats "add to model_info file" on every line (the findings still say where to add it).
- "Source image" says that there is no source image in this run and points to the input files.
- GGUF models of LLM / VLM nodes that list only the file name (e.g. QwenVL GGUF, files in sub folders of
  `models/LLM`) are found, hashed and matched against the model_info file. The vision projector
  (`mmproj*.gguf`) next to such a model is listed too, marked as derived – it is loaded automatically and does
  not appear in the workflow, but has a license of its own.

### Credits
- New **CREDITS** section: every model with creator and license, every node package with publisher, license
  and repository, and the attribution your licenses require.
- Node package credits are read from the installed packages themselves (`pyproject.toml`, LICENSE file,
  git remote) – nothing to maintain.
- Model creator: your model_info table is preferred; if it has none, the creator stated in the model file
  (safetensors `modelspec.author`, GGUF `general.author` / `general.organization`) is used. The report says
  where each value comes from. A license stated in the file is shown as "License in file … not verified" – it
  does not replace your table and does not change the grade.

### Readability
- Without a Production Context the LEGEND only explains severity and evidence (no grade scale, no triage note).
- Consent / approval fields show "n/a – none declared" when talent, union work or third-party material is
  declared absent, instead of UNKNOWN.
- The triage box is short: grade, reason, open points, model licenses, reproducibility. The scale, severity,
  evidence and principle explanations moved to a **LEGEND** section at the end of the report.
- Node numbers and node names are left out of the `.txt` / `.pdf` where they do not help a reviewer (latent
  source, seed node, "loaded by", "used by" numbers) – they remain in the `.json`. Findings that point to a node
  to fix (API node, credential) keep the number.
- Inactive nodes are summarised (counts, plus bypassed loaders with their model file); the full list is in the
  `.json`.
- A written studio / client approval on file turns the approval findings to *low*; the grade reads
  "C – APPROVAL ON FILE".
- Clearer labels, placeholders and tooltips: "final cut" also covers ads, packaging and print ("final result");
  the manual field for reference images asks for origin and rights, not the file name.

## 1.2.0 – 2026-10-24

### Added
- **Pertineo Production Context** (new node): declares production, project / episode, shot, vendor,
  purpose, final cut, story-critical, execution environment, unreleased material, personal data,
  talent likeness / voice, third-party material, trademarks, union-covered work, whether external
  tools store / train on the data, available approvals and consents, and reviewers. Connects to the
  new optional input `production_context` of Collect Metadata. Recorded as *declared*, never as verified.
- Audit report – **findings** with severity, responsible department (Legal / rights, Talent & consent,
  Data protection / IT security, Production / studio approval, VFX supervision / QC, Documentation)
  and evidence class (observed / derived / declared / external evidence required).
- Audit report – **indicative triage A–D** (low-risk candidate, review required, written approval
  indicated, indeterminate) and five **guiding principles** answered yes / no / unknown with the reason.
  Clearly marked as an orientation, not an approval and not legal advice.
- Audit report – input files with role and SHA256; bypassed, muted and unconnected nodes listed as
  *not part of the run*; seed control mode; settings of every executed node in the JSON (key ones such
  as ControlNet, IP-Adapter, upscale, mask in the text); save nodes; workflow type; identity-related
  capabilities (face swap, identity adapters, face restoration, voice / lip-sync, pose transfer);
  remote inputs; reproducibility status with what is missing.
- Credentials in node inputs (API keys, tokens) are redacted in the report and raise a critical finding.
- **PDF export**: optional `write_pdf` on Save Image + Metadata writes the report as A4 PDF with a
  thumbnail, without extra dependencies. Characters the standard PDF font cannot show (e.g. Chinese)
  become `?`, with a note in the PDF; `.txt` / `.json` keep the full text. The file counter also skips
  existing `.pdf` files.
- model_info: new columns **Separate license** (yes / no) and **License reference** – a model whose
  public license does not allow commercial use is shown as *covered by a separate license* instead of an
  open point. Further new columns: Creator, Attribution (listed as a finding), Training data.
- model_info: **family rows** – a pattern with `*` / `?` in `File` (e.g. `*minimax_h3*`) covers every
  matching model file. An entry for the exact file wins; empty cells are filled from the family row.
  Model Info and LoRA Loader + Info nodes use family rows as well.
- Templates (`model_info.example.ods` / `.csv` / `.json`) and the example workflow updated.

### Changed
- "To check" in the report now lists the findings with severity and department. Reports saved as JSON
  by 1.1.x still render as before.
- Everything that is not known is shown as **UNKNOWN** in the report: undeclared context answers, missing
  manual fields (`UNKNOWN – not provided`), missing license-check dates, unrecorded separate licenses,
  commercial-use values outside yes / no / restricted / unclear, hashes not computed, values computed in
  the graph that could not be recorded, unknown seed mode, package versions and environment values.
  A license without a commercial-use value is a finding of its own.
- The triage box shows the full A–D scale with the current grade marked; "To check" and the guiding
  principles explain severity, evidence classes and when YES / UNKNOWN is given.

All new inputs are optional and appended at the end; existing workflows keep working.

## 1.1.1 – 2026-10-24

### Fixed
- Audit report: node package versions now show the version that is **installed and ran**, not the
  version stored in the workflow when the node was added (that one can be outdated). If they differ,
  the report notes "workflow saved with …". Git checkouts show "x.y.z (git <commit>)", registry
  installs just "x.y.z".

## 1.1.0 – 2026-10-24

### Added
- New node group **Audit** (`Pertineo/Audit`):
  - **Pertineo Collect Metadata** – collects an audit record of the run from the executed graph:
    environment (ComfyUI, frontend, Python, torch, CUDA, GPU, OS), all model files with SHA256 and
    AutoV2 (cached), source / license / commercial use from a user-maintained `model_info.json`
    (missing entries are marked UNKNOWN, never guessed), custom node packages with versions, API nodes,
    sampler settings with linked values resolved to constants (computed values such as joined prompts
    are taken from this run's output cache), prompts per sampler, resolutions,
    frames / fps / duration, five manual audit fields and optional author / company (with a switch
    to leave them out). Outputs a human-readable text and JSON.
  - **Pertineo Save Image + Metadata** – saves images (PNG 8 / 16 bit, EXR 32-bit float) and the
    `.txt` / `.json` report with guaranteed identical base names; one pair per batch image; never
    overwrites; embeds prompt, workflow and audit JSON in PNGs.
  - **Pertineo LoRA Loader + Info** – loads a LoRA and outputs its trigger words, base model and
    license info from `model_info.json`.
  - **Pertineo Model Info (LoRA / Checkpoint / Diffusion Model / VAE / Text Encoder / ControlNet /
    Upscaler)** – look up name, base model, trigger words, recommended settings and license of any
    model file without loading it.
- model_info as **spreadsheet (`.ods` with formatting, `.xlsx`, `.csv`)** or JSON, read with the
  standard library; header row found automatically, free column order; an empty `model_info.csv` is
  created in `<user>/pertineo_vfx/` on first use. Fields `name`, `version`,
  `released`, `base_model`, `trigger_words`, `recommended`, `checked`, `autov2`, `_disclaimer`.
  The report warns on a hash mismatch and when a LoRA's base model differs from the main model.
- Templates `model_info.example.ods` / `.csv` / `.json`; real `model_info.*` files are
  git- and registry-ignored.
- Every report states that license data comes from the user's own file and is given without warranty.
- `model_info.example.json` template and `example_workflows/audit_example.json`.
- README: Audit section, missing rows for Empty Audio and Frames for Model, development note.

### Notes
- These nodes were developed with AI assistance (Claude by Anthropic). Concept, VFX requirements,
  testing in production pipelines and maintenance are by Julia Kietzmann.
- No new dependencies. Existing Matting and I/O nodes are unchanged.

## 1.0.0 – 2026-10-12

- First release: Trimap from Matte, ViTMatte Tiled Refiner, ViTMatte Tiled (Sequence),
  Load Image Sequence, Save Matte Sequence, Empty Audio, Frames for Model.
