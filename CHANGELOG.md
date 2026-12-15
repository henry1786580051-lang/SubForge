# Changelog

## v1.4.0 - 2026-12-15

[中文发布说明](.github/release-notes/v1.4.0.md) · [Compare with v1.3.9](https://github.com/henry1786580051-lang/SubForge/compare/v1.3.9...v1.4.0)

### Transcription and original audio review

- Add Cohere Transcribe 2 on Apple Silicon through MLX. The model library downloads and verifies the model files, tracks download progress and shows which engine can run. Transcribe 2 and Whisper each work independently.
- Use Transcribe 2 native word timings. Keep MLX Whisper native timings when optional English alignment is unavailable. Verify alignment downloads before marking a model ready, including retries after damaged downloads.
- Recheck low-confidence English words and short interjections with bounded audio windows, including cases without a timestamp gap. Preserve recognized words at the end of the recording when there is no room for a separate timestamp, and flag the uncertain timing.
- Review quantities and units against the audio. Distinguish laughter and repeated vehicle chimes from speech omissions. Retain ambiguous regions for review, including speech mixed with laughter.
- Improve two-speaker handovers for both video and audio-only inputs. Use the separate speaker model and fresh acoustic evidence to assign recovered words to a speaker.

### Segmentation and translation

- Preserve word timings, model names and decimals through a second segmentation pass. Keep time expressions, quantities, short actions and descriptions such as “one and a half stops better noise reduction” intact when source timing allows it. Flag unresolved boundaries when evidence is missing.
- Separate greetings, time expressions and vehicle introductions. Keep complete model variants together and protect speaker changes and long pauses.
- Reuse a translation only when its relevant context matches. Use nearby dialogue to interpret short responses and reduce repetition across adjacent Chinese cues, including superlatives completed by a relative clause.
- Add context-selected English-to-Simplified-Chinese glossaries for photography and automotive reviews. Distinguish camera menu names and post-processing vocabulary, formal vehicle terms and conversational driving expressions.
- Use the same OpenAI compatibility logic for connection checks and translation. Check for visible output and respect provider-specific token budgets and reasoning settings.
- In Chinese punctuation formatting, replace an internal pause or punctuation cluster with two ASCII spaces and remove line-final punctuation. Preserve decimal points, identifiers and paired quotation marks. Apply the same setting to previews, recovered translations and local repairs.

### Subtitle review and editing

- Add a review queue with nearby cues, playback, issue priority and optional local translation repair. Check structure and fidelity before applying edits to the current document. Keep model settings separate from subtitle review.
- Add bilingual search, scoped replacement, cue and time jumps, continuous multiline editing, redo and resizable columns. Improve macOS document commands, appearance, keyboard navigation and dark mode.
- Skip unused missing-translation checks for untranslated documents and avoid repeated linear lookups when building the review queue.

### Saving, recovery and compatibility

- Detach task previews from the previous document. Restore the original document on cancellation, failed recovery or unreadable results. Automatically number conflicting output and recovery names, including simultaneous writes.
- Associate word timing and hidden speaker labels with a specific document revision. Preserve evidence for unchanged source lines during translation edits and Save As. Older files without trustworthy metadata may need matching audio for alignment.
- Preserve overlapping ASS events, styles, layers, positions, comments and encoding during supported edits. Request a separate export when an effect cannot be rewritten safely. Reject unrepresentable blank lines in SRT and VTT before writing.
- Preserve music cues and read repeated bilingual speaker labels correctly. Allow a missing translation to be filled without applying the length limit for edits to an existing translation.
- Isolate test caches from the developer workspace. Improve desktop type checking and packaged runtime checks.

### Verification and distribution

- 3,927 Python tests and 144 frontend tests passed locally. The 35 external integration cases were excluded. Ruff, Pyright, TypeScript, ESLint, production frontend and documentation builds passed.
- The Sienna and Rivian full-track regressions matched their word, speaker and timing baselines. All 43 marked speaker changes in the Sienna sample were separated. These checks describe the test material only.
- Distribute a macOS Apple Silicon DMG, a Windows x64 installer and SHA-256 checksums. The macOS app uses an ad-hoc signature and has no Apple notarization. Speech, alignment and speaker model weights require separate downloads.

## v1.3.9 - 2026-10-29

### Opening presentations and complete vehicle identifiers

- Separate a greeting/channel introduction from the following vehicle presentation using original word timings. Allow the short opening to change cue count, so the complete vehicle can occupy one cue and its generation/flagship description can follow separately.
- Protect brand/model identifiers, spaced letter/number identifiers and drive labels from being split. Recognize complete vehicle appositions and scoped channel introductions as valid boundaries, so later normalization retains the intended layout.
- Feed the configured CJK reading budget into LLM translation. Try one compact rewrite of an overlong opening, retaining confirmed terminology and accepting it only after ownership, identifier, numeric and independent fidelity checks. Preserve faithful overflow with a review notice rather than truncate facts.
- Recognize a number before sentence-final punctuation as owned by that source cue. Repeated model/calendar years no longer trigger a false cross-key duplication error; genuine borrowing and decimal-prefix protection remain covered.
- Replay the reported Lexus opening from four source layouts, with exact word/timing retention, idempotence, speaker/language/pause guards, multilingual identifiers, rejected rewrite and cancellation regressions. A bounded 38-second official `deepseek-flash` production run preserves every opening source token and keeps `2026 Lexus ES350H Premium All-Wheel Drive` in one cue. The opening becomes four cues; the model translation is 17 reading units against a soft target of 16, with facts preserved.

### Syntax units, Chinese structure and reliable recovery

- Plan a variable number of cues around evidenced source phrase breaks. Keep conditional complements, modal/adverb/action groups, engine specifications, nominal heads and vehicle identifiers together, using unchanged raw words and timestamps. Preserve speaker, language, pause and provenance guards.
- Make source-backed Chinese structure defects mandatory review candidates, including stranded modifiers, conditions, qualification phrases, split engine terms and duplicated clause frames. Exclude complete disposal predicates, compound words and independently timed spoken hesitations from hard error rules. Move an adversative across a pause only with explicit source support and independent ownership/fidelity validation.
- Resolve physical up/down pronouns from nearby lift, window or roof context. Reject an event-happening translation when that source evidence instead establishes a physical lowering or raising action.
- Accept an exact, ordered enumeration of model identifiers without requiring invented Chinese filler; reject changed/reordered names and ordinary English prose.
- Review intact recovery regions independently when a genuinely missing cue prevents whole-document completion. Preserve the last usable checkpoint if finalization fails, propagate cancellation, avoid further review calls after provider failure, and expose missing, reviewed, unchecked and unresolved items in task results and the desktop UI.
- Validation: 3309 local Python tests and 77 frontend tests passed; 35 external integration tests were deselected. Ruff, frontend lint/build and Pyright (0 errors, 29 existing warnings) passed. Official `deepseek-flash` production replays cover the full 5691-word Porsche transcript and 11 reported/additional windows. The final replay bypassed local response caches and produced 623 bilingual cues; after correcting the last numeric-rule false positive, the unchanged output passes all 622 mandatory boundary checks. Preserve 130 cues over the soft CJK reading target rather than remove facts.
- Distribute the locally built Apple Silicon DMG and the standard Windows x64 EXE built by GitHub Actions. Validate both the packaged and installed runtime before publication. Model weights remain separate; macOS uses ad-hoc signing without Apple notarization.

## v1.3.8 - 2026-10-27

### Transcription hallucination review

- Detect repeated phrases across word-level cues before WhisperX transcription is exported. Review suspect spans against original audio using two different local decoding contexts and independent speech detectors. Preserve genuine repetitions and short replies; uncertain spans retain their text in a recovery file and require review.
- Bound acoustic review, bypass ASR cache, propagate cancellation, and protect verified non-speech holes from gap recovery while retaining nearby voices.
- Add the human-confirmed Roush Mustang regression: 20 invented “Are we recording now?” phrases are replaced by the corroborated “Oh yeah.” reply, with every word outside that interval unchanged. The final speech coverage audit passes on the full recording.

### Processing and local API reliability

- Block transcription and translation before they can replace unsaved subtitle edits, preserving the document and undo history.
- Validate loopback Host and browser Origin for HTTP and WebSocket requests. Reject cross-site requests, preserve same-origin access on dynamic desktop ports, and allow the port 3000 development frontend only in source builds.
- Keep loopback health and access-protection checks independent of system proxies. Packaged runtime checks verify that rejected writes leave a disposable subtitle unchanged and normal writes still work.
- Validate the selected managed alignment model and let custom alignment models load without requiring the language's default model.
- Enforce the web-research deadline during connection and response streaming. Close active transports on timeout or cancellation, and reject late responses before caching.

### Automatic web terminology verification

- Automatically verify terminology through DeepSeek Search/Fetch before LLM translation on authenticated official DeepSeek clients, without a separate switch. Keep source citations, a separate seven-day evidence cache, and a maximum of three searches plus two fetches per task. Reuse returned page content; tool failures fall back to ordinary translation.
- Apply verified names only to the subtitle that owns the observed phrase. Evidence cannot change spoken numbers, model years or specifications and does not rewrite original subtitle text. Preserve sources, accepted terms and request counts in task results; other providers never send credentials to these tools.
- Default new DeepSeek profiles to the official `deepseek-flash` model name while preserving existing selections and third-party provider IDs. Add a bounded, opt-in live A/B evaluation command using the production translation pipeline.

### Settings cleanup

- Fix the additional-language transcription switch's pill shape and click target while preserving on/off and unsupported-device behavior.
- Remove the unnecessary model recommendation button and the transcription hardware-status panel.
- Remove the free-model module, including web/native navigation, frontend API types, backend routes, scanner service and its unused profile-status helper.

### Validation and distribution

- 3153 local Python tests passed; 35 external integration tests were deselected. All 72 frontend tests, frontend lint, production build and Ruff passed; Pyright reported 0 errors and 29 existing warnings. Regression coverage includes repetitions, original audio, genuine replies, conflicting evidence, cancellation, budgets, cache bypass, recovery handoff, unsaved edits, local request protection, custom alignment and interrupted web responses.
- Original-audio decoding and the full-recording final speech coverage audit passed for the reported repetition. Native UI checks cover preserved edits and corrected bilingual subtitle import. These checks do not establish universal transcription or translation accuracy.
- Distribute the Apple Silicon DMG built locally and the standard Windows x64 EXE built by GitHub Actions. Both packaged and installed runtime checks are required before publication. Model weights remain separate; macOS signing is ad hoc, without Apple notarization.

## v1.3.7 - 2026-10-17

### Native import panel and localization

- Own and explicitly close each macOS import panel before returning a selected path, including cancel and error paths. A dismissed panel is no longer retained with its media preview. Prevent concurrent import panels while preserving the native all-files filter.
- Declare Simplified Chinese in the macOS bundle and configure only the current process's native UI language before AppKit starts. Import titles, buttons and file-type filters use Chinese without changing system language preferences.

### Validation and limitations

- 3037 local Python tests passed, with 35 external integration tests deselected; 68 frontend tests and frontend lint passed. Ruff passed and Pyright reported 0 errors with 29 existing warnings. Regression coverage includes preview lifetime, cancellation, exceptions, repeat import, concurrent picker requests, main-thread dispatch and process-local localization.
- Verified the packaged macOS panel's Chinese sidebar, search, buttons and file types, video import metadata, repeat open/cancel, all-files filtering and subtitle selection. Preview cleanup and failure paths have lifecycle regression coverage; no system audio loopback measurement was performed.
- macOS Apple Silicon DMG is built and verified locally. GitHub Actions builds the standard Windows x64 EXE and checks both the packaged and installed runtime. Model weights remain separate; macOS signing is ad hoc, without Apple notarization.

## v1.3.6 - 2026-10-15

### Chinese subtitle boundary repair

- Detect stranded Chinese focus markers such as 甚至, 尤其是 and 特别是, including punctuation that previously concealed an incomplete cue. Require these boundaries to enter repair and reject rewrites that leave them unresolved.
- Relocate an existing focus marker only with explicit English support and the existing speaker, language, adjacency and pause protections. Boundaries across visible pauses still require validated contextual rewriting.
- Report only subtitles whose text actually changed as corrected; an unchanged accepted window is no longer logged as a successful correction.

### Validation and limitations

- 3021 local Python tests passed, with 35 external integration tests deselected. Ruff passed; Pyright reported 0 errors and 30 existing warnings. Regressions cover the reported GLC boundary, punctuation, quoted words, lossless relocation, protected pauses/turns/languages, and overlapping repair windows.
- Reviewed all 697 cues in the reported GLC bilingual subtitle and manually corrected 19 groups affecting 37 Chinese cues. Cue numbers, timings and English were preserved. This subtitle review is distinct from the automated regression tests; it does not establish universal translation accuracy. No paid translation API was called.
- macOS Apple Silicon DMG is built and verified locally; the standard Windows x64 EXE is built and installation-smoke-tested by GitHub Actions. Model weights remain separate; macOS signing is ad hoc, without Apple notarization.

## v1.3.5 - 2026-10-14

### Short missing-speech recovery

- Nominate short internal speech gaps with at least one second of strict VAD evidence and 50% voiced coverage. The previous two-second floor missed a complete sentence in a 2.094-second exported gap.
- Preserve the broader context repair by default. When unrelated context differs, retry with shared nearby three-word anchors whose word edges agree within 200 ms. A filler difference in the next sentence no longer rejects an independently corroborated missing sentence.
- Permit one additional wider context decode when the initial decodes disagree, within the existing 180-second total audio budget. Added words still require two independent decodes agreeing on text, quantities and audio position; unresolved or budget-limited candidates retain review warnings.
- Compare explicit dollar amounts and thousand-dollar spellings as one acoustic quantity while preserving exact values and the `-ish` approximation. Do not equate approximate amounts with precise amounts, or ignore changed pronouns, negation, signs or decimals.

### Validation and limitations

- 2980 local Python tests passed with 35 external integration tests deselected. All 68 frontend tests and frontend lint passed. Repository Ruff passed; Pyright reported 0 errors and 30 warnings.
- 133 targeted regression tests passed, covering real GX omission fixtures, timing anchors, amount approximation, conflicting decodes, retry budgets, cancellation, non-speech exclusions and transcription recovery APIs.
- Original-audio MLX Large V3 decoding, production WhisperX alignment and final coverage recovery repaired the two reported GX omissions. The bilingual output added two cues and adjusted four adjacent cues; all other subtitle text and timings were preserved.
- No paid translation API was called. This is sample-specific missing-speech validation, not a guarantee of universal ASR accuracy. Other uncertain timing or acoustic candidates remain review items.
- macOS Apple Silicon DMG is built locally; the standard Windows x64 EXE is built and installation-smoke-tested by GitHub Actions. Model weights remain separate from installers; macOS signing is ad hoc, without Apple notarization.

## v1.3.4 - 2026-10-05

### Transcription and translation recovery

- Complete transcription with an advisory when isolated short words need acoustic review. Keep the words and timestamped review notice, and allow translation to continue; actual unresolved speech gaps retain recovery/error handling.
- Establish the saved editor baseline from persisted recovery snapshots and revision-only completion events. Generated subtitles no longer appear as unsaved user edits and block the next processing task.
- Preserve protection against processing genuinely unsaved edits, stale task updates, and late file loads. Added regression coverage for transcription-to-translation handoff through saved output and recovery files.

### Speech coverage and isolated short replies

- Audit WhisperX word coverage against original audio after final timing, filtering and deduplication. Detect speech hidden by stretched lexical timestamps without mutating the exported timeline.
- Attempt bounded context recovery with matching surrounding anchors and independent decode agreement. Reject native timestamp fallback that crosses a gap boundary or repeats a nearby phrase.
- Choose shared splice-safe anchors and accept equivalent kilometre number/unit spellings while preserving values, signs, decimal points, pronouns and negation.
- Review isolated one- or two-word subtitles using independent speech detectors, native no-speech probability and forced alignment. Repeated decoded text alone does not clear a candidate; missing or conflicting evidence preserves it for review.
- Keep intentionally excluded foreign-language ranges and confirmed non-speech evidence through chunk merging and final gap checks. Reject repairs that reinsert words into confirmed non-speech intervals.
- Bound isolated-short-speech review to three local windows of up to 30 seconds each. Automatic deletion currently requires the local MLX backend; other backends retain uncertain candidates. Keep at most 20 lightweight diagnostic reports without audio copies or LLM calls.

### Validation and limitations

- 2969 local Python tests passed with 35 integration tests deselected, using the checksum-pinned bundled FFmpeg runtime. All 68 frontend tests, frontend lint and production build passed. Repository Ruff passed; Pyright reported 0 errors and 30 warnings.
- Regression tests cover advisory completion, saved recovery baselines, genuine unsaved edits, actual coverage failures, and persisted transcription output continuing through translation without external API calls.
- The installed Apple Silicon app passed backend HTTP startup checks; the reported 6735-segment subtitle file was preserved unchanged and restored with a clean saved state. This check did not run a paid translation or repeat the complete transcription.
- Earlier local audio development cases exercised missing-speech recovery and music/short-reply controls. Uncertain or conflicting evidence remains a review item; these cases do not establish universal ASR accuracy or recovery success.

## v1.3.3 - 2026-09-18

- Repair source-backed structural dependencies before translation, including cleaned text mapped conservatively to unchanged word timing. Preserve raw words and speaker evidence, honor configured length limits, and report dependencies that cannot be repaired safely.
- Add atomic historical bilingual boundary repair with bounded windows, contextual translation, semantic validation and per-window rollback. Include an opt-in GLM whole-file review tool that writes separate artifacts.
- Accept Chinese enumeration punctuation in preserved numeric lists and source-supported Chinese localization of EV, while retaining checks for altered numbers and omitted model identifiers.

### Validation and limitations

- 2913 local Python tests and 62 frontend tests passed. Repository-wide Ruff and frontend lint passed; Pyright reported 0 errors and 30 warnings.
- GLM development validation accepted 17 historical repair windows and rolled back 3, producing 706 cues from 713. All resulting cues were reviewed in 30 overlapping windows. This is historical repair and whole-file review, not an ASR or end-to-end production rerun.
- Complex dependencies remain unresolved and model audits can miss errors. Local detection consumes no LLM tokens; total pipeline token savings are not established.

## v1.3.2 - 2026-09-17

### Subtitle processing

- Protect repeated model identifiers, charging levels and compact technical phrases at subtitle boundaries. Preserve word timing and speaker ownership; refuse reconstruction when cleaned text no longer matches its word alignment.
- Repair stranded deadline clauses and quantity/unit requirement lists without importing the following cue's facts. Protect generation labels such as Mark V and restore percentage-triggered translation guidance.
- Add source-scoped semantic review candidates for charging levels, trim names, remaining range, reversed action/protection roles and negative observations. Reject malformed formatting residue in translation output.

### Workspace and model downloads

- Replace overflowing quality tiles with a responsive subtitle-check list, translation coverage and selectable issue groups. Separate timeline/reading/missing-translation checks from advisory continuous/long cues; local checks are not semantic quality scores.
- Show model-download bytes, measured speed and smoothed remaining-time ranges. Handle warm-up, cache/resume, unknown totals and stalled connections without stale estimates; keep verification separate from successful completion.
- Clear download telemetry on task termination and retain cancellation support for multi-file model downloads.

### Validation and known limitations

- 2863 Python tests passed (35 integration tests deselected); 62 frontend tests passed. Ruff and frontend lint passed; Pyright reported no errors and 29 warnings.
- Full GLM-5.3-flash paired development test: 732 new-rule cues versus 719 ablated-control cues, all translated and reviewed across 53 blinded windows. GLM flagged 21 versus 28 candidates; 14 windows favored the new rules, 11 the control, and 28 tied. These are model judgments, not confirmed error rates or holdout accuracy.
- The new pipeline used 832170 tokens versus 847915 for the control in this single run. Neither general token savings nor semantic completeness is guaranteed: observation-to-requirement changes and cross-cue repetition still occur, and GLM also missed clear defects.
- The domain-precision prompt experiment remains development-only and disabled by default. Source subtitles, credentials and evaluation logs are not distributed with installers.
- Apple Silicon DMG and standard Windows x64 EXE; no separate CUDA installer. macOS signing remains ad hoc, without Apple notarization or App Store distribution.

## v1.3.1 - 2026-09-08

### Desktop experience

- Unified the native macOS window material and sidebar navigation, keeping subtitle content opaque and readable. Fixed dark toolbar appearance and replaced nested navigation bezels with a single animated selection surface.
- Standardized inspector grouping, rounded hover surfaces, selector sizing, long engine names, and nested control padding. Current model names, precision variants and availability are visible; advanced options and model paths use progressive disclosure.
- Consolidated shared controls and added a development-only inspection gallery excluded from production. Added keyboard subtitle editing, persistent save status, accessible error messages, actual backend progress messages and cancellation feedback.

### Document and task safety

- Promote uploaded subtitles to durable app-data storage on save so session cleanup cannot delete saved edits. Native-opened files retain save-in-place, and subsequent saves follow the returned persistent path.
- Atomically import subtitle paths and contents; preserve the old document on read failure, block replacement during tasks or unsaved edits, and detach prior task updates.
- Keep task previews separate from the saved baseline. Block processing stale files while edits are unsaved, and protect running previews from editing, structural changes and undo.
- Keep the save lock across navigation and track saved snapshots without clearing newer edits.
- Serialize configuration writes and wait for successful persistence before task startup; workspace controls reflect confirmed values.

### Verification and distribution

- Local regression: 2792 Python tests passed, 11 skipped; 54 frontend tests passed. Ruff, ESLint and production build passed. Pyright reported no errors and 29 warnings.
- Packaged UI checks covered upload, edit, repeated save and persistence after application exit. Concurrency and failure cases use controlled regression tests; no paid transcription/translation calls were made for this release.
- macOS Apple Silicon DMG and GitHub Actions Windows x64 EXE. No separate CUDA installer; local macOS signing is ad hoc, not notarization or App Store submission.

## v1.3.0 - 2026-09-06

### Desktop Experience

- Redesigned the import, transcription, and subtitle workspace with a consistent sidebar, clearer task status, collapsible processing options, and a readable, opaque subtitle editor.
- Added a native macOS toolbar for import, processing options, cancellation, and export. macOS 26 uses system Liquid Glass controls; older systems retain native fallback controls, and Windows retains the web toolbar.
- Added system/light/dark appearance, short transitions, and support for reduced motion, reduced transparency, and increased contrast. Bundled Solar icons locally with attribution so the interface does not depend on an external icon service.
- Reworked settings into grouped categories and diagnostic logs into a task/detail view. Added loading, empty, error, and retry states, deferred request-body rendering, and protection against stale detail responses.
- Added up to 30 undo steps for subtitle editing, deletion, and merging, plus import/save/undo/settings shortcuts that preserve normal text-field editing behavior.

### Subtitle And Transcription Fixes

- Expanded compact and spaced tire specifications into their spoken form for English forced alignment, then restored the original display text. Restoration now requires evidence for both ends of expanded tokens.
- Applied bounded timing budgets to recognized tire specifications. When enhanced-audio alignment ends a specification too early, a short original-audio alignment can extend its tail with confidence and neighboring-onset checks; it does not move the following word or run another Whisper decode.
- Checked cancellation before loading optional alignment dependencies, so cancelling a local timing repair still works on a minimal installation without WhisperX.
- Protected numeric compound modifiers such as `six-speed`, standalone quantities before capitalized plural population names, and ambiguous prepositions followed by explicit object pronouns. Complete clauses, meaningful pauses, and protected speaker boundaries retain their safeguards.
- Prevented boundary normalization from rebuilding partially translated input and losing existing translations.
- Made preservation diagnostics deterministic, accepted narrowly evidenced Chinese DCT/RPM equivalents, and retained exact gear-count/unit checks. Successful identical fidelity verdicts can be reused within a task; changed inputs, rejected verdicts, and cancellation remain protected.
- Added narrowly scoped completed-phrase exclusions to Chinese boundary diagnostics. These local tests do not establish independent semantic non-inferiority of the full translation pipeline.

### Guides And Validation

- Updated the LLM-facing subtitle post-editing protocol and optimization guides to separate source corrections, stylistic edits, deterministic bug fixes, and quality/cost experiments.
- Local Python regression: `2789 passed, 11 skipped`; frontend: `32 passed`. Release checks also cover static analysis, a production frontend build, and packaged runtime verification.
- Real-audio tire-specification checks ended at 1:50.010 without enhancement and 1:49.993 with enhancement plus local correction, before the next word at 1:50.090 and 1:50.083 respectively. These are sample-specific timing results.
- The latest airport replay preserves atomic word text, timestamps, and speaker ownership. Across five development videos and 3492 machine/reference boundary records, only its two targeted boundaries change.
- No general translation-quality or token-saving claim is made. Earlier GLM experiments had mixed semantic results; a rejected price-equivalence extension is excluded. The final retained subset has offline regression evidence, but has not received a new paired full-pipeline live-cost validation. No paid translation API was called for this release build.

### Packaging

- macOS Apple Silicon: `SubForge-1.3.0-macos-arm64.dmg`, built locally with a verified sealed app inside the image.
- Windows x64: `SubForge-1.3.0-windows-x64-setup.exe`, built and installation-smoke-tested by GitHub Actions. No separate CUDA installer is produced.
- Pinned PyInstaller to 6.20.0 for CI and the SDK 26 native bootloader. Synchronized frontend, runtime, and bundle versions, including the settings credits.
- Installers exclude user credentials, local subtitle files, and separately downloaded model weights. macOS signing remains ad hoc, not Apple notarization or App Store distribution. Older macOS appearance fallback is implemented but has not been visually tested on an older physical system.

## v1.2.1 - 2026-09-04

### Fixed

- Closed the 3.5–6 second gap between short and long MLX speech-recovery checks. Strong speech evidence now triggers a bounded neighboring-utterance confirmation when ordinary context decodes disagree or the next subtitle starts too early. Added text requires matching words and audio positions from two local decodes; no new model is needed.
- Preserved unresolved short-gap warnings through ASR caching, chunk merging, desktop previews, and CLI output. Partial transcripts are saved separately as `_recovery.srt` with the affected time ranges instead of silently reporting completion or overwriting a previous transcript. Existing long-gap adaptive retries remain in place.
- Removed the two-speaker minimum from automatic diarization, so a single narrator is no longer forced into multiple clusters. Fixed-count and two-primary-speaker modes retain their separate policies.
- Fixed semantic-repair requests losing the current subtitle's identity and contextual evidence, and unified grouped-number handling to avoid false rejections of equivalent quantities.
- Expanded boundary checks for place names, coordination, incomplete predicates, connective ownership, pronoun objects, and comparative phrases. Chinese repair checks preserve subjects, semantic roles, and complete reading units without allowing cross-speaker or cross-language text movement.

### Improved

- Added evidence-backed semantic-action and recurring-place checks, including negative examples and preservation tests. Repairs remain selective; this does not enable full-document high-effort reasoning or replace the validated translation pipeline.
- Added a scoped local Qwen 3.8 adapter for loopback OpenAI-compatible servers, tested with LM Studio: bounded context, one concurrent request, batches of at most ten, and model-specific output/reasoning controls. Cloud model workloads and adapters are unchanged; local-model quality is not claimed to match the cloud baselines.
- Refined evaluation admission criteria, sample provenance, rule-level diagnostics, and single-speaker/dialogue safeguards in the optimization guide and benchmark tooling.

### Validation And Limits

- Local Python regression: `2591 passed, 35 deselected`; frontend tests: `26 passed`.
- Two complete runs of the 19:46 Toronto sample recovered the same 24 missing words, producing 3351 words instead of 3327. Other text and timestamps outside the target region were unchanged; exports had zero overlaps, invalid durations, or unresolved speech-coverage warnings. Runs took 198.42 and 210.82 seconds on the development machine.
- This is a measured omission repair, not a claim of zero recognition errors. The quoted speaker's opening five words still have a late diarization transition; that separate boundary issue is not presented as fixed.
- Existing translation regression evidence and targeted tests are retained. Release packaging does not rerun paid translation APIs or establish a new universal translation-quality score.

### Packaging

- macOS Apple Silicon: `SubForge-1.2.1-macos-arm64.dmg`, built locally.
- Windows x64: `SubForge-1.2.1-windows-x64-setup.exe`, built and installation-smoke-tested by GitHub Actions. No separate CUDA installer is produced.
- Frontend, Python runtime, and bundle version are synchronized. Installers exclude user credentials, subtitle samples, and separately downloaded large model weights.

## v1.2.0 - 2026-08-31

### Added

- Adds a dedicated free-model availability page for NVIDIA's hosted catalog, with bounded, cancellable probes and separate results for responding, rate-limited, restricted, incompatible, and unavailable models. A successful probe is an availability check, not a translation-quality or quota guarantee.
- Adds model-specific NVIDIA adapters for DeepSeek V4, GLM-5.3, Kimi K3, and Nemotron 3 Ultra. Model-family translation rules remain shared where appropriate, while endpoint-specific reasoning controls, output budgets, timeouts, and retry policies stay isolated.
- Adds reproducible translation-quality manifests, offline replays, boundary diagnostics, evidence checks, repair planning, and task-level request/token/retry telemetry for evaluating future changes without replacing the validated production pipeline.
- Expands the SRT post-editing protocol and contributor optimization guides, including source/timing preservation, single-speaker versus dialogue checks, sample provenance, and acceptance gates.

### Improved

- Extracts English and Chinese boundary detectors into focused modules with shared features and registries, preserving the existing production selection policy instead of enabling an unvalidated candidate workflow.
- Removes keyword-triggered canned sentence rewrites that could introduce facts or delete qualifiers. Remaining local repairs require evidence from the current text and respect target language, speaker changes, language changes, and meaningful timing gaps.
- Preserves validated translations when a later semantic-repair request fails, prevents overlapping repair windows from overwriting newer content, and avoids rerunning the complete finalizer when recovery has already failed once.
- Keeps DeepSeek and switchable-reasoning models selective: routine translation and format checks do not become whole-document thinking passes. GLM/Kimi effort and Nemotron thinking are handled by their own adapters.
- Preserves durable evaluation reports under `artifacts/` during a clean desktop build and continues to keep a single managed macOS app output.

### Fixed

- Fixed task start/cancel races, duplicate starts, stale cancellation responses clearing newer tasks, and delayed file loads overwriting edits made in the subtitle editor.
- Fixed live preview updates becoming inconsistent after missing or out-of-order WebSocket messages; version gaps now recover from complete snapshots, and terminal results are protected from later mutable updates.
- Fixed chunked transcription previews showing only a local chunk instead of cumulative subtitles on the global timeline.
- Fixed failed or cancelled translation tasks losing usable recovery output when the requested folder was not writable. Recovery falls back to a task-specific application work directory and retains an existing temporary checkpoint if both persistent saves fail.
- Fixed cleanup releasing same-file task locks while cancelled blocking workers were still running.
- Fixed bilingual SRT, VTT, and ASS re-import handling, Unicode download filenames, and exact-file authorization for generated outputs.
- Fixed the disabled text-optimization option still entering optimization paths.
- Fixed packaged FasterWhisper missing its Silero VAD data on macOS, while allowing Intel builds that intentionally omit this optional engine. Packaged WhisperX smoke checks now match each platform's actual ASR runtime.

### Validation

- Python offline regression: `2414 passed, 35 deselected`; frontend: `26 passed`.
- Ruff, TypeScript, ESLint, Next.js production build, and whitespace checks passed. Pyright reports `0 errors` with 29 existing warnings.
- Regression coverage includes translation preservation, retry isolation, recovery finalization, task lifecycle races, preview revisions, bilingual parsing, and packaging resources.
- The final safety audit used existing development samples only; this release does not claim a new end-to-end translation accuracy score or a measured API-token reduction.

### Packaging

- macOS Apple Silicon: `SubForge-1.2.0-macos-arm64.dmg`, built locally.
- Windows x64: `SubForge-1.2.0-windows-x64-setup.exe`, built and installation-smoke-tested by GitHub Actions. No separate CUDA installer is produced.
- Release assets are collected in a draft and published only after verification; historical release notes are retained.
- Large ASR, forced-alignment, and speaker models remain separate downloads. Existing settings and model directories are not included in the installers.

## v1.1.18 - 2026-08-27

### Improved

- Adds first-class GLM-5.3 and GLM-5.3-Flash request handling on Zhipu's official endpoint while keeping provider-specific controls isolated from other OpenAI-compatible services.
- Maps SubForge's selective reasoning policy onto GLM-5.3's always-on thinking contract: routine translation and validation use low effort, while confirmed semantic repairs use high effort.
- Keeps task-wide translation instructions and global context in a stable prompt prefix for GLM requests, improving automatic context-cache reuse across subtitle batches.
- Applies the existing wait-and-retry policy to temporary Zhipu GLM API throttling instead of failing an otherwise recoverable subtitle task.

### Fixed

- Fixed GLM-5.3 requests failing when generic translation paths attempted to disable thinking, which this model family does not support.
- Fixed source-dependent style guidance fragmenting the reusable GLM prompt prefix and reducing cache effectiveness.

### Validation

- Python: `1795 passed, 11 skipped`.
- Focused GLM provider, retry, prompt-layout, and translation validation coverage: `647 passed`.
- Ruff and whitespace validation passed; desktop packaging verification completed for the release build.

### Packaging

- macOS Apple Silicon: `SubForge-1.1.18-macos-arm64.dmg`.
- Windows x64: `SubForge-1.1.18-windows-x64-setup.exe`, built and smoke-tested by GitHub Actions.
- Whisper, forced-alignment, Community-1, ECAPA, and DeepFilterNet models remain separate on-demand downloads.

## v1.1.17 - 2026-08-25

### Improved

- Audits word-level MLX coverage against high-confidence speech activity and restores short omissions only when two differently sized context windows decode the same new words.
- Carries exact-content timing metadata from transcription into subtitle processing, allowing final sentence cues to receive bounded acoustic tail extension without reanalyzing unchanged media.
- Expands spoken English amounts, currency ranges, percentages, years, models, and units before forced alignment, then restores display tokens with character-level mapping that tolerates contractions, sentence splits, and isolated unaligned words.
- Extends cross-cue boundary review for subjects, predicates, complements, comparison phrases, sentence adverbials, names, numeric heads, and dialogue continuations while retaining selective reasoning for confirmed semantic risks.
- Isolates third-party model downloads in cancellable worker processes and closes decoded audio resources deterministically.
- Stores configured API credentials in the operating-system credential store when available and resolves only the secret needed by the active operation.

### Fixed

- Fixed short spoken phrases disappearing inside otherwise covered MLX transcription ranges.
- Fixed compact numeric tokens receiving only a fraction of their spoken duration when one unrelated alignment word was missing or tokenized differently.
- Fixed duplicate word cleanup shortening the surviving subtitle instead of retaining the later acoustic end time.
- Fixed sentence cues ending before sustained speech, including cases where VAD continuation crosses one short following cue; extension remains bounded and never creates timeline overlap.
- Fixed isolated word-level hallucinations over music surviving without corroborating speech evidence.
- Fixed translation progress overcounting repeated preview updates and final subtitle processing losing access to the source media timing context.
- Fixed repeated macOS Keychain prompts caused by resolving every saved provider credential during application startup.
- Fixed DMG staging replacing an explicitly configured stable macOS signing identity with an ad-hoc signature.
- Fixed long-running model downloads retaining uncancellable workers after the user cancels a task.

### Validation

- Python: `1786 passed, 11 skipped`.
- Ruff and whitespace validation passed.
- Regression coverage includes MLX omission recovery, mixed-language alignment, spoken-number restoration, conservative sentence-tail extension, cross-cue boundary ownership, credential persistence, and cancellable model downloads.
- The corrected Heathrow sample exports 303 cues with zero overlaps and zero empty translations; reported amount, date, comparative, political-subject, and sentence-tail cases were checked against the source audio.

### Packaging

- macOS Apple Silicon: `SubForge-1.1.17-macos-arm64.dmg`.
- Windows x64: `SubForge-1.1.17-windows-x64-setup.exe`, built and smoke-tested by GitHub Actions.
- Whisper, forced-alignment, Community-1, ECAPA, and DeepFilterNet models remain separate on-demand downloads.

## v1.1.16 - 2026-08-22

### Improved

- Protects open complements, fixed expressions, and cross-cue dependency pairs during sentence boundary selection so semantic units are not split merely to satisfy a preferred subtitle length.
- Uses document-level evidence before correcting recurring ASR homophones, keeping genuine acoustic terms intact when the surrounding transcript does not support a correction.
- Detects manufacturer-introduced product identifiers and carries their canonical form into later translation and validation windows.
- Distinguishes audio demonstrations from visual demonstrations and expands automotive guidance for vents, one-touch windows, equipment parity, and figurative reviewer language.
- Keeps native reasoning selective: ordinary translation and format validation remain non-reasoning operations, while confirmed ownership, word-order, and proper-name risks receive focused review.

### Fixed

- Fixed phrase fragments such as `write home about`, `sound system`, and open `put` complements being separated across subtitle boundaries.
- Fixed recurring `bass/base` ASR ambiguity being corrected without sufficient document evidence.
- Fixed official seat, package, and system names drifting between adjacent translation batches.
- Fixed quiet components being translated as human behavior, audio playback being described as something shown on screen, and automatic window controls losing their established meaning.
- Fixed Traditional Chinese characters and Latin proper names not owned by the source or confirmed context leaking into Simplified Chinese output.

### Validation

- Python: `1682 passed, 11 skipped`.
- Ruff and Pyright passed with `0 errors`; whitespace validation passed.
- Full DeepSeek V4 Flash regression: 618 bilingual cues with zero empty translations, placeholders, untranslated cues, Traditional-script leakage, or timeline overlaps.
- The full regression completed 351 successful API requests with a 66.6% prompt-cache hit ratio; native reasoning remained confined to confirmed high-risk review windows.

### Packaging

- macOS Apple Silicon: `SubForge-1.1.16-macos-arm64.dmg`.
- Windows x64: `SubForge-1.1.16-windows-x64-setup.exe`, built and smoke-tested by GitHub Actions.
- Whisper, forced-alignment, Community-1, ECAPA, and DeepFilterNet models remain separate on-demand downloads.

## v1.1.15 - 2026-08-19

### Improved

- Adds an opt-in hybrid-language mode for fixed-language WhisperX tasks. The selected language remains primary, while sustained foreign-language speech can be locally re-decoded and aligned with its own model.
- Persists per-segment language metadata across SRT task boundaries so mixed English, Japanese, Korean, and other source material reaches alignment and translation validation intact.
- Refines long-video processing into 30-minute overlapping chunks and retries only coverage-failed sections at progressively smaller sizes instead of discarding an otherwise valid transcription.
- Adds document-level alias and lexical evidence for recurring names and technical terms, while requiring repeated support before correcting phonetic ASR variants.
- Preserves imagery, contrast, irony, and rhetorical force with concise idiomatic Chinese; native reasoning remains limited to confirmed semantic ownership, difficult word order, and proper-name repairs.

### Fixed

- Fixed hour-long WhisperX jobs failing at a chunk boundary or appearing to finish the remaining video after an early single-worker failure.
- Fixed short Japanese speech being mislabeled as Korean from isolated weak probes; language confirmation now uses sustained voiced evidence, script evidence, and local continuity.
- Fixed forced-alignment echoes such as repeated suffix words and numeric `two/too` fragments surviving into final word-level subtitles.
- Fixed forced alignment erasing otherwise valid native MLX word timestamps when only part of a segment lacked alignment coverage.
- Fixed complete provisional translations being reported as failed even after document-level finalization could repair and validate every subtitle key.
- Fixed Japanese source text being accepted as a Chinese translation merely because both scripts contain CJK characters.
- Fixed recurring cross-cue errors involving modifiers, comparative complements, proper names, acronyms, localized units, open clauses, and adjacent semantic duplication.

### Validation

- Python: `1573 passed, 11 skipped`.
- Frontend: `3 passed`; ESLint and Next.js 16.3 production build passed.
- Ruff, Pyright (`0 errors`), whitespace validation, and VitePress production build passed.
- Full DeepSeek V4 Flash regression: 247 bilingual cues, zero empty translations, placeholders, untranslated cues, timeline overlaps, or unstable English boundaries.
- The full-sample source stream retained 99.87% normalized token similarity; differences were verified as duplicate ASR echoes or explicit filler removal.
- The mounted DMG passed packaged FastAPI, FFmpeg, MLX Metal, PyTorch MPS, WhisperX, pyannote, and speaker-assignment smoke checks.

### Packaging

- macOS Apple Silicon: `SubForge-1.1.15-macos-arm64.dmg`.
- Windows x64: `SubForge-1.1.15-windows-x64-setup.exe`, built and smoke-tested by GitHub Actions.
- Whisper, forced-alignment, Community-1, ECAPA, and DeepFilterNet models remain separate on-demand downloads.

## v1.1.14 - 2026-08-15

### Improved

- Added conservative speech-gap recovery around MLX transcription and forced alignment without globally rewriting correct timestamps.
- Kept single-speaker and dialogue translation strategies separate while expanding general subject, modifier, complement, connector, and adjacent-duplication audits.
- Improved complete live previews, periodic recovery snapshots, task cancellation, and automatic recovery-file loading after a failed translation.
- Added a redesigned DMG drag-install window, duplicate build-output cleanup, and packaged MLX Metal, MPS, WhisperX, FFmpeg, and backend smoke checks.
- Added the ChatGPT SRT final-review protocol for preserving cue keys, timelines, source text, and semantic ownership during manual review.

### Validation

- Python: `1405 passed`; 35 integration tests excluded by release configuration.
- Frontend tests, Ruff, Pyright, Next.js, VitePress, and packaged macOS smoke checks passed.

### Packaging

- macOS Apple Silicon: `SubForge-1.1.14-macos-arm64.dmg`.
- Windows x64: `SubForge-1.1.14-windows-x64-setup.exe`.

## v1.1.13 - 2026-08-12

### Improved

- Separates single-speaker and multi-speaker subtitle strategies: monologues retain the proven local repair path, while dialogue receives anonymous speaker context, turn-aware boundary auditing, and narrowly scoped multi-turn repairs.
- Uses DeepSeek V4 Flash native reasoning only for confirmed semantic ownership or difficult Chinese word-order repairs. Routine translation, formatting checks, candidate audits, retries, and deterministic dialogue cleanup remain non-reasoning operations.
- Adds conservative dialogue boundary protection for numeric ranges, proper names, comparison complements, discourse frames, trailing fillers, modifiers, coordinated subjects, and tightly edited speaker handoffs.
- Uses a second speaker-embedding pass to confirm proposed short-interjection and label corrections before changing production speaker assignments.
- Treats the two-speaker preset as two primary speakers with room for short advertisement or inserted voices; fixed-count mode remains strict.
- Extends global terminology context to use spoken letter-by-letter spellings as strong evidence for one canonical person or product name.

### Fixed

- Fixed multi-speaker translations shifting questions, subjects, comparisons, temporal frames, or conclusions into adjacent subtitle keys.
- Fixed repeated Chinese conclusions, isolated conjunction subtitles, stranded numeric ranges, and placeholders such as “merged into previous” surviving final validation.
- Fixed native-reasoning requests consuming the output budget without returning final JSON by using low reasoning effort, a larger final-answer budget, and bounded non-reasoning fallback.
- Fixed LLM provider changes reusing a stale global client or cache entry from a different Base URL or API key.
- Fixed an explicitly cleared custom prompt falling back to an older persisted prompt.
- Fixed the subtitle workspace allowing the active model to diverge from Settings; it now displays the selected provider and model as read-only task configuration.
- Fixed standalone web addresses being reported as untranslated content while retaining translation requirements for URL calls to action.
- Fixed exported dialogue subtitles exposing internal speaker labels.

### Validation

- Python: `1201 passed, 11 skipped`.
- Multi-speaker translation regression suite: `22 passed` after final dialogue-sequence additions.
- Ruff, whitespace validation, and Next.js production build passed.
- Full 54-minute two-speaker DeepSeek V4 Flash test: 826 bilingual cues, zero real empty translations, zero placeholders, zero suspicious duplicates, and zero hard Chinese boundary failures.
- Compared with the initial dialogue run, reasoning requests fell from 68 to 32 and reasoning tokens from 260,392 to 79,528 while preserving the final quality audit.

### Packaging

- macOS Apple Silicon: `SubForge-1.1.13-macos-arm64.dmg`.
- Windows x64: `SubForge-1.1.13-windows-x64-setup.exe`, built and smoke-tested by GitHub Actions.
- Whisper, forced-alignment, Community-1, ECAPA, and DeepFilterNet models remain separate on-demand downloads.

## v1.1.12 - 2026-08-11

### Improved

- Uses DeepSeek V4 Flash native reasoning selectively for difficult semantic ownership, terminology, and Chinese word-order repairs instead of spending the reasoning budget on routine translation and JSON-format checks.
- Records reasoning requests, final-answer availability, accepted and rejected repairs, and fallback requests so reasoning efficiency can be diagnosed without exposing chain-of-thought content.
- Adds bounded whole-document evidence for vehicle names, trims, brands, and technical terms that may be absent from sampled context windows.
- Promotes explicit ASR corrections from global terminology while requiring repeated document support before applying a phonetic model-name correction.
- Strengthens Chinese subtitle fidelity for negated comparisons, irony, direct answers, colloquial acronyms, elliptical units, numeric self-corrections, automotive controls, suspension descriptions, and trim names.
- Expands conservative English boundary protection for `rev matching`, ordinal gear names, separated `take ... away` constructions, revised-component phrases, and negated comparisons.

### Fixed

- Fixed native-reasoning calls occasionally returning reasoning without a usable final JSON answer; the task now retries through a bounded non-reasoning fallback instead of losing the repair.
- Fixed globally sampled context missing a recurring model or phonetic ASR variant that appeared outside the beginning, middle, and ending transcript windows.
- Fixed correct source meaning being weakened or changed by literal translations of domain phrases such as racing line, fresh slate, vehicle trim names, and ride-quality terms.
- Fixed abandoned spoken numbers being translated twice and elliptical automotive values such as `20 softer` or `1 to 2,000 RPM` losing their intended scale.
- Fixed added editorial labels such as “讽刺地” entering the final subtitle when the label was not spoken in the source.
- Removed stale Finder-style ` 2` source and test copies that could be collected by pytest and fail CI against obsolete interfaces.

### Validation

- Python: `1111 passed, 11 skipped`.
- Translation and boundary regression suite: `337 passed`.
- Ruff, whitespace validation, and Next.js production build passed.
- Verified that repair validation preserves subtitle keys, source ownership, timeline data, and already-correct neighboring translations.

### Packaging

- macOS Apple Silicon: `SubForge-1.1.12-macos-arm64.dmg`.
- Windows x64: `SubForge-1.1.12-windows-x64-setup.exe`, built and smoke-tested by GitHub Actions.
- Whisper, forced-alignment, Community-1, ECAPA, and DeepFilterNet models remain separate on-demand downloads.

## v1.1.11 - 2026-08-09

### Improved

- Publishes the final subtitle snapshot with the task-completion event so the editor can update immediately without waiting for a later poll.
- Writes SRT files through one atomic UTF-8 BOM and CRLF path for reliable Microsoft Word, WPS, macOS, and Windows interoperability.
- Extends conservative English boundary normalization for hyphenated attributive phrases, `what`-clause subjects, `one of these/those` noun phrases, and vehicle-type compounds.
- Preserves a natural boundary after complete phrases such as `ease of use` when the following prepositional phrase belongs to the next readable subtitle.

### Fixed

- Fixed completed translation results occasionally remaining stale in the preview because the completion event raced the final preview update.
- Fixed exported SRT files opening as mojibake in Microsoft Word despite appearing correct in WPS or UTF-8-aware editors.
- Fixed sentence ownership errors around `day-to-day / life`, `Toyota electric / vehicles`, and `what I really wanted to show / was`, which could move Chinese meaning into the wrong cue.
- Fixed SRT reads preserving a BOM as subtitle content by decoding with `utf-8-sig`.

### Validation

- Python: `1020 passed, 11 skipped`.
- Ruff, whitespace validation, and Next.js production build passed.
- Added focused regression coverage for terminal task snapshots, SRT byte encoding, import/export round trips, and translation boundary validation.

### Packaging

- macOS Apple Silicon: `SubForge-1.1.11-macos-arm64.dmg`.
- Windows x64: `SubForge-1.1.11-windows-x64-setup.exe`, built and smoke-tested by GitHub Actions.
- Whisper, forced-alignment, Community-1, ECAPA, and DeepFilterNet models remain separate on-demand downloads.

## v1.1.10 - 2026-08-08

### Improved

- Reads the active LLM provider, Base URL, API key, and model as one immutable task snapshot instead of combining independently cached fields.
- Sends the frontend's expected provider and model with each subtitle task and rejects stale page state before any model request is issued.
- Makes the full-pipeline test runner provider-neutral, with explicit service and model overrides plus preflight validation.
- Extends English boundary normalization for vehicle model years, mixed-number measurements, opinion markers, fixed phrases, coordinated predicates, `what ... use ... for`, and instrument-name boundaries.
- Adds focused Chinese style validation for resultative degree statements, vehicle use-case subjects, discourse markers, numeric shorthand, and exact ten-thousand number equivalents.
- Runs boundary normalization again after short-cue merging so a merge cannot expose a new unchecked dependency.

### Fixed

- Fixed the video pipeline test silently preferring legacy `MIMO_*` variables over an explicitly requested DeepSeek-compatible configuration.
- Fixed task requests silently ignoring a user-visible model change and calling whichever provider happened to remain active in backend settings.
- Fixed model discovery and connection tests reading stale flat LLM fields instead of the active provider profile.
- Fixed legacy mixed-provider profiles retaining another provider's endpoint or model after switching services; credentials remain isolated and preserved.
- Fixed invalid combinations such as a MiMo endpoint with a DeepSeek model reaching the network.
- Fixed DMG assembly adding Finder/provenance metadata after signing; the exact app inside the writable image is now cleaned and strictly verified before final compression.
- Fixed subtitle boundaries splitting `2026 / Ford F-150`, `five / and a half`, `don't get me / wrong`, `little puny / RPM gauge`, and related dependent structures.
- Fixed literal or incomplete Chinese results such as “这就是安静模式下它有多安静”, vehicle-use percentages with the wrong subject, and cue-final attributive `的`.

### Validation

- Python: `1013 passed, 11 skipped`.
- LLM routing regression suite: `63 passed`.
- Ruff and Next.js production build passed.
- Verified that MiMo endpoint plus DeepSeek model is rejected before network access and that legacy MiMo variables no longer override a DeepSeek test run.
- Verified the mounted DMG checksum, `/Applications` link, app signature, and `1.1.10` bundle version.

### Packaging

- macOS Apple Silicon: `SubForge-1.1.10-macos-arm64.dmg`.
- Windows x64: `SubForge-1.1.10-windows-x64-setup.exe`, built and smoke-tested by GitHub Actions.
- Whisper, forced-alignment, Community-1, ECAPA, and DeepFilterNet models remain separate on-demand downloads.

## v1.1.9 - 2026-08-08

### Improved

- Finalizes Chinese subtitle punctuation with one final save, one preview serialization, and one editor update instead of repeating temporary SRT writes and full snapshot publication.
- Sends field-level preview patches for large same-shape subtitle updates and removes duplicate completed-task subtitle payloads from WebSocket events while retaining REST and reconnect compatibility.
- Virtualizes the subtitle editor so long files render only visible rows while preserving dynamic row heights, empty-translation navigation, selection, keyboard focus, and inline editing.
- Prefers semantically safer English display boundaries around degree complements such as `resonate so deeply` and `became so widespread`.
- Expands the conservative Chinese boundary audit to cover incomplete reason constructions and stranded `变得` predicates without changing timestamps or source text.

### Fixed

- Fixed DeepFilterNet3 first-run downloads hanging indefinitely at `Enhancing audio with DeepFilterNet3...` after a partial model archive was left in the cache.
- Replaced DeepFilterNet's implicit unbounded model download with a pinned, size- and SHA-256-verified download using bounded connection/read timeouts and atomic extraction.
- Added recovery for incomplete DeepFilterNet3 caches and fallback to the original audio when enhancement is unavailable, so ASR can continue instead of losing the transcription task.
- Isolated DeepFilterNet3 in packaged desktop builds and added download, model-load, and audio-chunk progress reporting plus stalled-worker termination.
- Fixed `in America / is because` being misclassified as a proper-name subject split, which could force a worse `resonate / so deeply` boundary.
- Fixed fragmented English cues causing invented Chinese subjects and unnatural translations such as “我们之所以如此扎根美国”.
- Fixed “之所以……部分原因” and “变得 / 如此” pairs bypassing the mandatory Chinese fluency-repair path.
- Fixed Chinese words beginning with `了`, such as `了解`, being mistaken for a standalone aspect particle and triggering unnecessary repair attempts.
- Fixed the final punctuation stage appearing slow because saving, serialization, WebSocket transfer, and full-table rendering were grouped under the same progress message.

### Validation

- Python: `967 passed, 11 skipped`.
- DeepFilterNet3 regression suite: `41 passed`; verified real inference in both the development runtime and the packaged macOS app.
- Split and translation regression suite: `237 passed`.
- Ruff, ESLint, TypeScript, and Next.js production build passed.
- Verified the reported 153-cue Blue Zone subtitle: affected boundaries now enter repair while the `了解` false positive no longer does.

### Packaging

- macOS Apple Silicon: `SubForge-1.1.9-macos-arm64.dmg`.
- Windows x64: `SubForge-1.1.9-windows-x64-setup.exe`, built and smoke-tested by GitHub Actions.
- Whisper, forced-alignment, Community-1, ECAPA, and DeepFilterNet models remain separate on-demand downloads.

## v1.1.8 - 2026-08-07

### Added

- Added direct navigation from the subtitle-quality empty-translation indicator to the affected subtitle row.
- Repeated clicks cycle through every empty translation while keeping the current selection unchanged and briefly highlighting the destination row.

### Improved

- Treats reliable Chinese magnitude conversions such as `20 thousand` to `两万` as preserved numeric meaning.
- Recognizes domain-introduction idioms such as `health promotion 101` translated as `健康促进基础常识`, without relaxing route numbers, room numbers, years, prices, model names, or technical specifications.
- Uses trimmed translation text consistently in quality totals, completion status, table placeholders, and translated-item counts.

### Fixed

- Fixed valid natural Chinese translations being rejected repeatedly by the numeric-fidelity validator, leaving empty cues in the recovery subtitle and failing the complete translation task.
- Fixed whitespace-only translations appearing complete in parts of the interface while the quality report correctly counted them as empty.

### Packaging

- macOS Apple Silicon: `SubForge-1.1.8-macos-arm64.dmg`.
- Windows x64: `SubForge-1.1.8-windows-x64-setup.exe`, built and smoke-tested by GitHub Actions.
- Whisper, forced-alignment, Community-1, ECAPA, and DeepFilterNet models remain separate on-demand downloads.

## v1.1.7 - 2026-08-05

### Added

- Added an optional dual-model speaker-verification gate: Community-1 proposes uncertain boundary corrections and WeSpeaker ECAPA-TDNN512-LM independently confirms them without storing enrolled voiceprints.
- Added reproducible AMI and VoxConverse diarization benchmarks covering strict DER, automatic speaker count, boundary quality, word-level speaker ownership, overlap protection, stability, and runtime.
- Added bounded automatic speaker detection for 2-10 participants and conservative overlap-aware assignment diagnostics.

### Improved

- Reduced non-overlap AMI word-speaker error from 4.70% to 4.61% with the dual-model verifier while preserving ASR text and timestamps; all sampled conditions remained non-regressive.
- Upgraded the bundled media runtime to pinned, checksum-verified FFmpeg/FFprobe 8.1.2 builds on macOS and Windows.
- Simplified the supported CLI and documentation around import, transcription, subtitle restructuring, translation, review, and export.
- Reduced desktop resources and dependency surface by retaining only modules used by the current Next.js, FastAPI, and pywebview application.

### Fixed

- Fixed semantic speaker-boundary heuristics overriding acoustically correct labels; they now act only as proposals behind conservative acoustic validation.
- Fixed packaged multi-speaker startup after dependency cleanup by retaining Pillow for the pyannote, torchmetrics, and torchvision import chain.
- Fixed stale media routes, configuration sections, and command help exposing features that the current desktop workflow no longer provides.
- Fixed FFmpeg package drift by downloading platform-specific archives with pinned versions, SHA-256 verification, safe extraction, and runtime codec checks.
- Fixed CI explicitly referencing retired test directories instead of discovering the maintained test suite.

### Removed

- Removed the retired PyQt desktop interface and its background-thread implementation.
- Removed unused subtitle burning, ASS styling, video synthesis, TTS, dubbing, bundled fonts, translation resources, legacy assets, commands, and tests.
- Removed PyQt, Fluent Widgets, Edge TTS, fontTools, CairoSVG, and related dependencies from the supported runtime.

### Packaging

- macOS Apple Silicon: `SubForge-1.1.7-macos-arm64.dmg`.
- Windows x64: `SubForge-1.1.7-windows-x64-setup.exe`, built and smoke-tested by GitHub Actions.
- Whisper, forced-alignment, Community-1, ECAPA, and DeepFilterNet models remain separate on-demand downloads.

## v1.1.6 - 2026-08-04

### Improved

- Made semantic splitting aware of the downstream target language so English place names, relative clauses, temporal modifiers, subjects, and predicates are less likely to be separated into awkward Chinese cues.
- Added a document-level Chinese boundary-fluency shortlist and conservative rewrite path for subject, adverbial, modifier, and neighboring-clause ownership problems while preserving subtitle keys, source text, and timestamps.
- Reallocated DeepSeek V4 reasoning to semantic translation audits and first-pass boundary rewrites; constrained copy-only splitting now uses non-thinking output to avoid exhausting the response budget before emitting a final answer.
- Kept content-safe LLM split results when only semantic-boundary or length feedback remains after retries, then applies deterministic normalization instead of replacing the entire batch with rule-based splitting.
- Allowed punctuation-only changes after the Latin source word sequence has been locked exactly, reducing unnecessary retries without permitting dropped, inserted, or reordered words.

### Fixed

- Fixed DeepSeek V4 Flash returning reasoning-only split responses after consuming the complete output budget.
- Fixed transient HTTP 429, 5xx, timeout, and connection failures immediately degrading subtitle batches instead of retrying with bounded exponential backoff.
- Fixed Chinese translations placing locations, subjects, time adverbials, or short semantic completions on the wrong side of a subtitle boundary.
- Fixed headless macOS test runs aborting near completion because subtitle tests created a windowed Qt application for thread-only behavior.

### Packaging

- Re-signs the exact staged app copy before DMG creation so Finder metadata cannot invalidate the distributed bundle.
- Publishes a locally built macOS Apple Silicon DMG and a standard Windows x64 installer built by GitHub Actions. Models remain separate on-demand downloads.

## v1.1.5 - 2026-08-02

### Added

- Added live MLX Whisper subtitle previews by streaming completed decode segments through the existing task WebSocket without changing the final ASR or forced-alignment result.
- Added provider-aware DeepSeek reasoning controls so focused semantic audits can use thinking while structured splitting, context extraction, translation, and constrained repair keep bounded output budgets.

### Improved

- Redesigned the transcription workspace around a full-height result list and compact timeline-quality summary after removing the unused video player.
- The transcription result list now retains every subtitle, reports the total count, follows new results while live, and stops auto-scrolling when the user reviews earlier entries.
- Parallelized independent Chinese boundary-fluency repair windows for long videos while preserving deterministic document order and validation.
- Reduced oversized long-video context and terminology payloads and added no-thinking fallback when a focused DeepSeek audit exhausts its structured response budget.
- Automatic speaker mode now degrades cleanly to normal transcription if diarization is unavailable, while explicit speaker modes still report configuration failures.

### Fixed

- Fixed the transcription workspace permanently showing only the last 6–8 subtitles.
- Fixed Apple Silicon MLX transcription publishing no subtitle preview until the entire ASR pass completed.
- Fixed macOS cloud-placeholder alignment and Community-1 model files being mistaken for usable offline models.
- Fixed desktop shutdown blocking the native window thread and appearing frozen while background model workers were still exiting.
- Fixed LLM duration logs stopping when response headers arrived instead of after the generated body had been consumed.
- Fixed malformed or empty structured LLM output aborting constrained optimization and targeted recovery loops before validation feedback could run.

### Packaging

- Publishes a locally built macOS Apple Silicon DMG and a standard Windows x64 installer built by GitHub Actions. Models remain separate on-demand downloads.

## v1.1.4 - 2026-07-30

### Added

- Added NVIDIA NIM as an isolated LLM provider with company-grouped model browsing, search, independent credentials, and persistent rate-limit recovery.
- Added native desktop file selection for media and subtitle imports so multi-gigabyte local files no longer need to be copied through the browser upload layer.
- Added a shared subtitle-length policy that exposes an English soft target and a semantic hard limit consistently across prompts, validation, boundary repair, desktop settings, and CLI processing.

### Improved

- Packaged Apple Silicon transcription now runs MLX Whisper in a monitored child process, keeping the desktop backend responsive and making cancellation deterministic.
- Strengthened sentence-boundary repair for dangling subjects, conjunctions, relative clauses, time adverbials, modifiers, and short speaker-assignment flips while preserving every source word and timestamp order.
- Strengthened translation ownership and document-level audits for shifted meanings, adjacent duplicates, untranslated residue, reasoning leakage, unsupported corrections, quantities, units, and model identifiers.
- The subtitle settings page now offers compact, balanced, relaxed, and custom English length modes and displays both the effective target and hard maximum.
- Video decoding pauses while transcription is active to reduce resource contention with ASR.

### Fixed

- Fixed browser and packaged desktop subtitle jobs ignoring the configured CJK and English length values.
- Fixed the LLM split validator and final boundary normalizer calculating different English hard limits.
- Fixed large desktop imports being duplicated into temporary upload storage and potentially freezing the interface.
- Fixed packaged MLX inference competing with the web backend in the same process and making long transcription jobs appear permanently frozen.
- Fixed macOS ad-hoc signing occasionally racing Finder metadata updates while assembling the app under Desktop.

### Packaging

- Publishes a locally built macOS Apple Silicon DMG and a standard Windows x64 installer built by GitHub Actions. No CUDA-specific installer is produced.

## v1.1.3 - 2026-07-28

### Added

- Added conservative mixed-language detection for WhisperX automatic source-language mode on Apple Silicon, including local re-transcription of high-confidence language switches and language-specific forced alignment.
- Added a recoverable missing-alignment-model prompt that shows the detected language, affected ranges, model details, and download progress without discarding the completed ASR pass.
- Added explicit choices to download and resume word alignment, continue with native sentence timing, or ignore confirmed foreign-language ranges.

### Improved

- Automatic source-language transcription now retains the original audio instead of applying DeepFilterNet, protecting short foreign-language passages from over-suppression.
- Mixed-language translation prompts now require each subtitle key to be translated from its actual spoken language rather than normalized to the surrounding primary language.
- Windows WhisperX automatic-language jobs now use the same missing-alignment-model decision flow for the detected primary language.

### Fixed

- Fixed automatic source-language jobs being constrained by a manually configured single-language alignment model.
- Fixed skipped alignment languages disappearing from word-timestamp output; they now retain the native sentence-level timestamps produced by ASR.
- Fixed the global LLM client bypassing the provider-aware client factory, which could prevent the MiniMax Anthropic-compatible endpoint from being selected correctly.
- Fixed the desktop fallback version label remaining on an older release number.

### Packaging

- This release publishes the macOS Apple Silicon DMG only. No Windows or CUDA installer is produced.

## v1.1.2 - 2026-07-27

### Improved

- Expanded long-video translation context from head/tail excerpts to representative windows across the full transcript, improving terminology and subject continuity in middle batches.
- Added conservative MiniMax M3 semantic checks for unambiguous ASR formatting and homophone errors, including spoken units, abbreviated model years, automotive controls, and model-facelift wording.
- Added whole-document translation finalization so recovery batches and normal batches receive the same semantic and cross-batch repetition checks.
- Strengthened numeric validation for `grand`/`K` magnitudes, grouped ASR numbers, model identifiers, and equivalent Chinese quantity notation.

### Fixed

- Fixed correct `mpg`/`mph` repairs being rejected when MiniMax returned equivalent Chinese unit wording.
- Fixed isolated fallback translations bypassing final semantic alignment checks and retaining a small number of wrong or neighboring meanings.
- Fixed repeated translations that crossed a batch boundary and survived otherwise valid per-batch responses.
- Fixed Chinese commas and periods only being removed at line endings instead of being replaced throughout translated subtitle lines while preserving decimals, identifiers, and English source text.

### Packaging

- Windows releases continue to provide the standard x64 installer only. No CUDA installer is produced for this release.

## v1.1.1 - 2026-07-26

### Improved

- Strengthened reflective MiniMax M3 translation with conservative, source-grounded alignment audits that repair only repeatedly confirmed subtitle mismatches.
- Improved dialogue translation fidelity for pronouns, titles, names, quantities, units, and probable ASR corrections while preserving natural Chinese phrasing across clause boundaries.
- Added focused revalidation after local repairs so corrected subtitles cannot silently retain neighboring content or unsupported details.
- Improved translation failure messages to distinguish provider and network failures from local subtitle quality-gate rejection.

### Fixed

- Fixed isolated untranslated English words being accepted as valid Chinese translations merely because they used title case.
- Fixed occasional translation expansion, compression, sentence ownership drift, and invented unit conversions in reflective batches.
- Fixed alignment repair accepting its own first-pass judgment without independent confirmation.

### Packaging

- Windows releases now provide the standard x64 installer only. The CUDA installer is not produced for this release.

## v1.1.0 - 2026-07-25

### Added

- Added dialogue-aware translation that uses anonymous speaker turns to improve replies, pronouns, ellipsis, intent, and tone without exposing speaker labels in final subtitles.
- Added a Windows CUDA 12.8 build for supported NVIDIA GPUs while retaining the standard Windows installer for broader compatibility.

### Improved

- Improved multi-speaker assignment and sentence grouping around hesitation, stutter, short interjections, and genuine speaker changes.
- Improved translation recovery for isolated mismatches and repeated phrases without rewriting valid neighboring subtitles.
- Improved Windows WhisperX device selection, model reuse, cancellation, and worker-process recovery.

### Fixed

- Fixed speaker labels, duplicated phrases, and occasional dialogue meaning drift in translated subtitles.
- Fixed MiniMax M3 partial-correction failures and false rejection of legitimate uppercase words and abbreviations.
- Fixed missing Silero VAD assets, transient FFmpeg download failures, and optional-dependency conflicts in Windows packaging and CI.
- Fixed oversized CUDA release packaging by publishing one installer EXE with three required BIN volumes.

### Installation note

- The Windows CUDA edition requires its EXE and all three matching BIN files in the same folder. See `.github/release-notes/v1.1.0.md` for the complete download instructions.

## v1.0.10 - 2026-07-24

### Added

- Added a compact forced-alignment model manager covering 41 languages, with search, download status, automatic source-language matching, and manual override support.

### Changed

- Multi-speaker transcription now always retains the original audio and skips DeepFilterNet candidate calibration, candidate ASR passes, and full-length denoising. Single-speaker audio enhancement remains available.
- WhisperX alignment settings now use automatic source-language matching by default. The transcription workspace shows only the model required by the current language.
- Legacy custom alignment-model settings are preserved as manual overrides instead of being replaced during configuration migration.
- DeepFilterNet uses bounded CPU threading on Apple Silicon to reduce avoidable contention during single-speaker enhancement.

### Removed

- Removed the obsolete adaptive multi-speaker enhancement pipeline and its redundant candidate transcription passes.

## v1.0.9 - 2026-07-22

### Added

- Added incremental subtitle preview events so transcription, splitting, optimization, and translation results appear while a task is still running without repeatedly transferring the complete timeline.
- Added task-scoped resource locks and terminal-state guards to prevent duplicate jobs, cancellation races, and late worker results from overwriting completed or cancelled tasks.
- Added shared audio-analysis contexts that reuse decoded waveforms, energy windows, and TEN-VAD inference across timing refinement and hallucination checks.
- Added thread-safe in-process caches for WhisperX forced-alignment models and Community-1 speaker-diarization pipelines.
- Added configurable LLM log detail levels. The recommended summary mode records task, latency, token, cache, and status metrics without persisting full prompts or responses.
- Added atomic file writes for settings, subtitle exports, native save-dialog output, and log clearing.

### Fixed

- Fixed live subtitle previews being delayed until the complete transcription or translation task finished.
- Fixed large preview snapshots and frequent partial-SRT writes causing avoidable serialization, WebSocket, and disk-I/O overhead.
- Fixed concurrent LLM requests being paired with the wrong response or leaving superseded retry entries in memory.
- Fixed API keys and Hugging Face tokens being returned to the frontend after they had been saved; settings now expose only configured-state metadata.
- Fixed switching LLM providers with a blank password field erasing the provider's previously stored API key.
- Fixed overlapping jobs operating on the same media or subtitle file and producing ambiguous completion state.
- Fixed packaged desktop builds silently reusing stale frontend output when a fresh frontend build failed.

### Changed

- LLM logs are grouped by task and load batch details only when selected, substantially reducing the default log view and response payload.
- Multi-speaker denoise calibration now keeps reusable ASR/alignment resources warm while comparing candidates and retains the original audio when enhancement risks weaker-speaker coverage.
- Removed unused legacy LLM diarization and duplicate ASR content-integrity modules from the runtime and desktop bundle.
- Expanded CI type checking and regression coverage across backend, ASR, translation, optimization, subtitle, thread, TTS, launcher, and packaging code.

## v1.0.8 - 2026-07-22

### Added

- Added adaptive multi-speaker audio enhancement that compares conservative DeepFilterNet settings and retains the candidate that improves recognition without suppressing quieter speakers.
- Added MiniMax M3 support through its native Anthropic-compatible endpoint, including provider-aware retry behavior and prompt-cache usage reporting.
- Added stricter translation ownership checks for neighboring subtitle keys, preserved model/spec tokens, duplicated target phrases, untranslated Latin residue, and incomplete English split boundaries.
- Added Korean/Chinese bilingual SRT parsing coverage, including decomposed Hangul filenames and either source/translation display order.
- Added packaged HTTP runtime smoke testing so desktop CI launches the real FastAPI server and checks its health endpoint before publishing installers.

### Fixed

- Fixed Windows desktop startup failing with `Unable to configure formatter 'default'` when Uvicorn initialized console logging inside a windowed PyInstaller executable.
- Fixed frozen desktop builds exposing missing standard streams to libraries and debug output, which could also break native file export calls.
- Fixed Windows upload, cache, and fallback log paths using Unix-only `/tmp` or `/private/tmp` locations.
- Fixed ffmpeg, DeepFilterNet, and Whisper.cpp subprocesses opening unwanted console windows on Windows.
- Fixed Windows long UNC media paths receiving an invalid extended-path prefix.
- Fixed English-only forced-alignment models being applied to Korean and other non-English transcription jobs.
- Fixed translated subtitles accepting merge notes, neighboring-key content, repeated translations, untranslated fragments, or misplaced model/spec values.
- Fixed subtitle optimization discarding the original batch when all LLM correction attempts failed validation.

### Changed

- Improved MiniMax M3 translation reliability with native Anthropic requests, stable system prompts, rate-limit waiting, and clearer token/cache metrics.
- Improved sentence splitting so English captions cannot end on obvious conjunctions, determiners, prepositions, or incomplete phrases.
- Improved desktop startup diagnostics by writing full backend startup traces to the platform temporary directory and allowing more time for antivirus-scanned Windows bundles to initialize.
- Updated Windows packaging to collect the required Colorama runtime explicitly and strengthened installed-app smoke tests.

## v1.0.7 - 2026-07-12

### Added

- Added provider-specific LLM profiles so each service keeps its own Base URL, API key, and model when users switch providers.
- Added recoverable subtitle output for failed translation jobs, preserving completed translations and applying Chinese punctuation cleanup before saving the recovery file.
- Added stricter final translation validation for empty, untranslated, and merge-placeholder responses, with focused retries for incomplete batches.
- Added a unified ASR scheme summary and self-test that clearly identifies the active engine, transcription model, forced-alignment model, hardware, and acceleration path.

### Fixed

- Fixed translation jobs failing near completion without saving the already completed bilingual subtitles.
- Fixed LLM responses such as `（合并至上一条）`, `内容同上`, and untranslated English lines being accepted as completed Chinese translations.
- Fixed switching LLM providers reusing the previous provider's API key.
- Fixed the desktop application hanging during shutdown while background work was still completing.
- Fixed clipped video controls in the transcription workspace and aligned the two lower quality panels with the video panel.
- Fixed inconsistent ASR engine card heights, a missing FasterWhisper icon, irregular model controls, and cramped reflection-mode spacing.

### Changed

- Redesigned Settings into dedicated LLM, speech recognition, subtitle processing, and file storage workspaces while retaining the existing backend configuration contract.
- Simplified speech-recognition settings into current scheme, engine, transcription model, word-level alignment, and advanced configuration layers; removed the duplicate default-model selector.
- Improved transcription and subtitle workspaces with stable responsive dimensions, clearer model states, and more consistent card alignment.
- Pinned GitHub Actions to `uv 0.10.11` so CI and desktop builds no longer depend on fetching the mutable `latest` version manifest.

## v1.0.6 - 2026-07-11

### Added

- Added final bilingual subtitle integrity validation. Every translated cue must retain its source text, timing, speaker, and a non-empty, non-placeholder translation before export.
- Added task-scoped WebSocket subscriptions and richer live subtitle previews for transcription and subtitle-processing jobs.
- Added cancellation callbacks for blocking desktop tasks so closing or cancelling the application can terminate active subprocesses cleanly.
- Added regression coverage for bilingual clause alignment, translation completeness, concurrent task updates, upload isolation, configuration validation, and packaged model handling.

### Fixed

- Fixed translated subtitles being split again by unrelated source/target character positions, which could create blank Chinese lines or attach a translation to the wrong English clause.
- Fixed failed translation chunks being silently replaced with source text and then exported as apparently completed subtitles.
- Fixed merge-placeholder responses such as `（合并至上一条）` surviving translation validation.
- Fixed desktop tasks failing to display intermediate transcription and translation results consistently.
- Fixed task progress moving backwards and late worker completion overwriting a cancelled task.
- Fixed application shutdown waiting indefinitely for blocking transcription or translation work.
- Fixed concurrent uploads with the same filename overwriting one another and added cleanup for abandoned session files.
- Fixed corrupted or invalid persisted settings silently falling back to unintended models or processing parameters.
- Fixed concurrent model downloads racing to replace the same destination.
- Fixed packaged WhisperX/MLX runtime initialization and model-path handling across source and desktop builds.

### Changed

- Bilingual subtitle cues are now structurally locked after source-language sentence splitting; long lines remain in the same timed cue and are left to the subtitle renderer to wrap naturally.
- Expanded CI to lint backend, launcher, and build scripts, run the broader offline Python test suite, and build/lint the Next.js frontend.
- Updated the architecture documentation to reflect the current Next.js, FastAPI, pywebview, MLX Whisper, WhisperX, TEN-VAD, and DeepFilterNet3 workflow.

## v1.0.5 - 2026-07-11

### Added

- Added Chinese subtitle punctuation beautification. After Chinese translation and bilingual resegmentation, Chinese commas and periods in translated lines are replaced with spaces for a cleaner subtitle appearance.
- Added a subtitle-processing setting to enable or disable Chinese punctuation beautification. It is enabled by default and runs locally without using an LLM or consuming tokens.
- Added a Windows x64 EXE installer built and smoke-tested by GitHub Actions.

### Fixed

- Fixed Windows desktop builds defaulting to the Apple Silicon-only MLX/WhisperX path. Windows now defaults to bundled Whisper.cpp and prevents selecting the unsupported WhisperX engine.
- Bundled the official whisper.cpp Windows CLI and required DLLs, and fixed Windows CLI invocation to use the current official command-line interface.

### Changed

- Release automation now publishes only the Windows EXE installer from GitHub Actions; ZIP bundles remain available only as short-lived CI artifacts.

## v1.0.3 - 2026-06-14

### Added

- Added an ASR model status panel that clearly shows the active engine, selected model, local model path, runtime readiness, and forced-alignment model state.
- Added a model self-test action so users can verify the current transcription configuration before starting a full job.
- Added backend model discovery and health-check APIs, including automatic detection of local MLX Whisper models.

### Fixed

- Fixed packaged macOS builds failing when MLX modules initialized Metal during PyInstaller analysis.
- Fixed MLX Whisper runtime resources not being available inside the installed macOS application.
- Fixed ambiguous WhisperX model selection and misleading manual-configuration labels for locally installed MLX models.
- Fixed WhisperX model resolution so the selected MLX model is consistently used by transcription jobs and model tests.

### Changed

- Improved WhisperX settings with explicit selected, locally ready, and on-demand download states.
- Simplified the ASR implementation by removing unused Bcut and Jianying transcription backends and their obsolete tests and documentation.
- Removed unused repository skills, starter assets, launcher scripts, and inactive Claude workflows.
- Reduced desktop packaging overhead by injecting the MLX runtime after PyInstaller analysis and verifying all required MLX resources in the final bundle.

## v1.0.2 - 2026-06-02

### Fixed

- Fixed Whisper.cpp word-level transcription dropping or misplacing quiet intro speech.
- Fixed smart split output covering silent/no-speech regions by running a second source-audio timing refinement after sentence reconstruction.
- Fixed subtitle timing refinement so VAD can trim both leading silence and trailing silence instead of only subtitle tails.
- Fixed RMS pause restoration cutting through Silero VAD-confirmed continuous speech in noisy driving footage.
- Fixed repeated Whisper.cpp text fragments around chunk/VAD boundaries.
- Fixed English smart-split spacing around punctuation, including cases like `everyone, welcome` and `Torrance, California`.
- Fixed dangling English fragments such as sentence parts split after `to`, `this`, or similar connector words.
- Fixed packaged macOS builds so DeepFilterNet3 denoising is available in the app bundle.

### Changed

- Disabled Whisper.cpp internal VAD for full-audio word timestamp runs to avoid missing quiet opening speech.
- Added live transcription and smart-split UI updates while processing.
- Improved macOS packaging for bundled torch, torchaudio, static ffmpeg/ffprobe, and denoise resources.
- Added regression tests for word-level timestamp preservation, repeated ASR text cleanup, VAD timing edge trimming, smart-split punctuation spacing, dangling-tail split avoidance, and post-split timing refinement.

## v1.0.1 - 2026-06-01

### Fixed

- Fixed Whisper.cpp model selection so local Whisper.cpp transcription no longer falls through to the Jianying path.
- Fixed bundled desktop app startup and whisper.cpp binary discovery for packaged macOS builds.
- Fixed ASR task cache reuse so new transcription requests do not instantly return stale subtitle files.
- Fixed subtitle translation/optimization cache reuse so the translation page does not display old processed subtitles.
- Fixed export actions on the transcription and translation pages.
- Fixed overlapping subtitle timestamps by normalizing boundaries before export.
- Restored silence-gap handling for Whisper.cpp output while preventing adjacent subtitles from collapsing into a continuous timeline.
- Improved ASR post-processing for long subtitle spans that cover internal silence, road noise, or music.
- Added conservative sentence-final tail trimming for noisy driving footage where RMS energy stays high after speech ends.
- Fixed bilingual subtitle re-segmentation so optimized and translated subtitles keep aligned source/target lines.

### Changed

- Improved local desktop packaging with bundled ffmpeg/ffprobe resources.
- Added regression tests for ASR cache behavior, Whisper.cpp routing, subtitle timestamp normalization, translation cache invalidation, optimizer cache invalidation, backend task status, and bilingual subtitle re-segmentation.
