# Design: Exact-tokenizer TPS counting for opencode-tps-meter

Status: draft, awaiting approval
Date: 2026-12-11
Related: installed host is OpenCode `1.19.6` (v1 plugin API), plugin `opencode-tps-meter@0.4.2`.

## Intent and why

The meter's live TPS uses a character heuristic (`chars / 4`) for the incremental
count. The final/settled numbers already come from provider-reported usage. The
heuristic is too coarse for Chinese, where the real ratio is closer to 0.5-0.7
tokens per character, so the live rate can be understated 2-3x.

Goal: on models with a known tokenizer, count the assistant's real BPE tokens
while streaming, so the live and final rates are exact. Keep provider usage as
the authoritative final value and as a cross-check/calibration for models without
a tokenizer.

## Goals

- Live instant/average TPS and total token count reflect the model's real
  tokenizer for configured models, on both the v1 event path
  (`message.part.delta` / `message.part.updated`) and the v2 event path
  (`session.text.delta`, `session.reasoning.delta`, `session.tool.input.delta`).
- Final total and settled average remain provider-reported
  (`tokens.output + tokens.reasoning`), unchanged in authority.
- Per-model tokenizer mapping, configured in `tps-meter.json`; unknown models
  keep working via the heuristic.
- Port the v2 per-model calibration factor to the v1 path so heuristic fallback
  models also converge toward provider counts.
- No regression to throttled rendering, subagent aggregation, or crash safety.

## Non-goals

- Counting prompt, system, tool-result, file or patch tokens.
- Reproducing chat-template or tool-call framing overhead token-for-token.
- Bundling tokenizers for every provider/model.
- Consuming token IDs directly from the provider (OpenAI-compatible SSE gives
  text deltas only).
- Upstreaming to the original repository (local fork only, for now).

## Constraints

- The published package is a built bundle in the OpenCode cache; editing it is
  fragile (reinstalls overwrite it). Fork the MIT source
  `https://github.com/ChiR24/opencode-tps-meter.git`, change source, build with
  Bun, and load the local `dist`.
- Host is OpenCode `1.19.6`; plugins are registered from
  `~/.config/opencode/tui.json` (`plugin` array for the TUI) and
  `~/.config/opencode/opencode.jsonc` (`plugin` array for the server/toast path).
  A local directory is loaded by path, not by `package.json` exports, so point
  at the built `dist` directory.
- Tokenizer file is HuggingFace `tokenizer.json`: BPE, 128k vocab, DeepSeek
  split regex, 1283 added tokens, ByteLevel decoder. Local copy:
  `D:\Tools\deepseek_v4_tokenizer\deepseek_v4_tokenizer\tokenizer.json`.
- Qwen tokenizers were located on `aiakos-server` (2026-12-11) and copied
  locally. All three configured Qwen models share the same base vocabulary and
  the same 247,587 merge table; on a mixed Chinese/English/code/emoji corpus
  their reference encoder produced identical ids to the 27B HF tokenizer, so
  one `tokenizer.json` serves all three. See "Tokenizer sources" below.
- Windows host; Bun is at `D:\Tools\bun\bun.exe`.
- Plugin code runs in the OpenCode host process; work per delta must stay small
  and never block the stream.

## Approaches considered

- A. Port only the v2 calibration factor to v1. Smallest change; still an
  estimate, with a 0.5-4 factor clamp that may not cover Chinese error.
- B. Use the model's real tokenizer for incremental counting, with heuristic +
  calibration as fallback. Chosen by the user.
- C. Show nothing live and print only provider totals at step end. Exact but
  loses the live meter's purpose; not chosen.

## Tokenizer sources (found 2026-12-11 on aiakos-server)

All three Qwen models resolve to the same tokenizer:

| OpenCode model | Server source | Local copy |
|---|---|---|
| `local-qwen3.8-27b/qwen3.8-27b` (vLLM, port 8000) | `~/Qwen3.8-27B-Deploy/models/Qwen3.8-27B-AWQ-INT4/tokenizer.json` (12,809,320 B, HF BPE, 248,044 vocab + 33 added, 247,587 merges) | `D:\Tools\tokenizers\qwen3.8\tokenizer.json` |
| `local-qwen3.8-flash-next/qwen3.8-flash-next` (Strata, port 8001) | `~/Strata-Qwen3.8-Flash-Next/data/packs/iq3_s/tokenizer/` (`vocab.json` 248,320, `merges.txt`, `token_type.json`, `pre=qwen35`) | `D:\Tools\tokenizers\qwen3.8-flash-next\` |
| `local-qwen4-35b-a3b/qwen4-35b-a3b` (Strata, port 8002) | `~/Strata-Qwen4-35B-A3B/data/packs/qwen4-35b-a3b-ud-q4_k_xl/tokenizer/` (`pre=qwen4`, `ignore_merges=true`) | `D:\Tools\tokenizers\qwen4-35b-a3b\` |

Findings that make one file sufficient:

- Both Strata packs have byte-identical `vocab.json` and `merges.txt` (same
  SHA-256), 248,320 tokens, 247,587 merges.
- The 27B HF vocabulary is a strict subset: 248,044 common tokens with zero id
  mismatches and an identical merge list; the 276 extra pack tokens are
  `[PAD248xxx]` placeholders, so ordinary text is unaffected.
- The 27B HF `pre_tokenizer` is the same `qwen35` rule used by the packs.
- Reference-encoder comparison over Chinese, English, code, emoji, digits,
  whitespace and a long mixed sentence produced identical ids for all three
  (including Qwen4 with `ignore_merges`).
- SHA-256 of the copied 27B file:
  `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`.

## Design

### Fork and wiring

- Fork location: `D:\Tools\opencode-tps-meter` (tooling, not a product repo).
- Build: `bun install && bun run build`, producing `dist/index.mjs`,
  `dist/tui.mjs`, `dist/v2/server.mjs`, `dist/v2/tui.mjs`.
- Register by local path in both `tui.json` (`plugin`) and `opencode.jsonc`
  (`plugin`), replacing the npm spec `opencode-tps-meter@latest`. Keep the npm
  spec commented so rollback is one edit.
- Keep a note in the fork README on how to rebase onto upstream releases.

### Tokenizer module

- New internal module `src/exactTokenizer.ts`, not a public package export
  (match upstream's policy of keeping helpers internal).
- Parser (decided): `@huggingface/tokenizers@0.2.0`, a pure-JS/TS HF-tokenizer
  implementation with zero dependencies. Spike verified on 2026-12-11: it loads
  both `tokenizer.json` files, matches the Qwen reference ids on the test
  corpus, round-trips all samples, and handles the inline `(?i:...)` groups and
  Unicode property classes these configs use. No WASM, so it bundles normally.
- Loading policy (decided): load per model lazily, cache per canonical path, and
  only in processes that render a meter.
  - v1 TUI (`src/tui.tsx`) and v2 TUI: exact enabled.
  - v1 server: exact only when `toastFallback` is on; otherwise pass no path.
  - v2 server: `createMeter(config)` gets `exactTokenizers: false`.
  - Trigger the load on `message.updated` (v1) / `session.step.started` (v2),
    before the first delta. If the tokenizer is not ready when a part begins,
    that part uses the heuristic and the next part uses exact; the tracker stays
    append-only and nothing already recorded is rewritten.
  - Memory is real: spike measured +138 MB (DeepSeek 6.3 MB file) and +184 MB
    (Qwen 12.8 MB file) of RSS per loaded tokenizer, so never preload the whole
    map at init.
- Counting is per-part and append-only, and exact without token offsets:
  - One state per part ID: `seenLen` (v1 full-part dedupe), the counter, and
    the counter's uncommitted buffer.
  - v1 `message.part.delta`: `added = delta`; v1 `message.part.updated` and
    v2 full-part events: `added = full.slice(seenLen)`; advance `seenLen` in
    both cases so the same text is never counted twice. Reasoning on v1 arrives
    only as full-part updates and uses the same path.
  - Exact counter algorithm (fuzz-verified 0/200 drift): buffer the uncommitted
    text; on each `add`, encode `buffer` with `add_special_tokens: false` and
    report the increase over the previous total. When the buffer exceeds 2048
    chars, try to commit the prefix before the last 1024 chars: if
    `encode(buffer)` starts with `encode(prefix)` (id-prefix match), that prefix
    is token-stable; add its token count to `committed` and drop it from the
    buffer. Cost is ~1.2 ms for a 4 KB encode, so per-delta work stays small.
  - When a tokenizer becomes ready after a part already began, that part keeps
    the heuristic counter; no mid-part swap.
- Failure (missing file, parse error, unsupported format, OOM) marks that path
  as failed for the process lifetime and falls back to the heuristic; it never
  throws into the host and never logs to the console (TUI log-leak rule).

### Config

Extend `tps-meter.json` (defaults keep current behavior):

```json
{
  "tokenizers": {
    "citos/deepseek-v4-flash": "D:/Tools/deepseek_v4_tokenizer/deepseek_v4_tokenizer/tokenizer.json",
    "local-qwen3.8-27b/qwen3.8-27b": "D:/Tools/tokenizers/qwen3.8/tokenizer.json",
    "local-qwen3.8-flash-next/qwen3.8-flash-next": "D:/Tools/tokenizers/qwen3.8/tokenizer.json",
    "local-qwen4-35b-a3b/qwen4-35b-a3b": "D:/Tools/tokenizers/qwen3.8/tokenizer.json"
  }
}
```

- Resolution order for a message: exact `providerID/modelID` key, then the
  model ID without provider, then a case-insensitive suffix match on the model
  ID, then no tokenizer.
- Merge semantics (my call, matching the code): `tokenizers` maps are merged
  key-by-key with the same precedence as every other setting — later sources
  win, so global overrides project, env/overrides override both. (The README
  says project wins; `loadConfigSync` actually applies global last, and this
  plan follows the code.) Unrelated keys keep today's shallow-merge behavior.
  Relative paths are resolved to absolute at load time against the directory of
  the file that defined that entry, so a merged map has no ambiguity; env and
  inline overrides resolve against `process.cwd()`.
- Env override for the first version is out of scope unless trivial.
- Absolute paths are used as-is.

### Calibration fallback

- Port `src/v2/metrics.ts` calibration (weighted by streamed tokens, clamps
  0.25-4, memory 20000 tokens) into the v1 code path.
- v1 persistence (my call): v1 `PluginContext` has no storage API, so the v1
  factor is in-memory per process only. It is not shared with the v2 ledger;
  the v2 ledger behavior is unchanged. This only affects fallback models
  (models without a tokenizer), not the DeepSeek path.
- The existing `correctedAverage` provider-ratio correction at settle stays.
- With a tokenizer active, calibration is bypassed for that model; the factor
  stays at 1.

### Final value

- Unchanged: provider `output + reasoning` replaces the streamed total on
  `message.updated` (v1) / `session.step.ended` (v2).
- Optional debug log: ratio `tokenizer_final / provider_final` once per step so
  we can validate the tokenizer mapping.

### Performance and safety

- Tokenizer instances cached; one load per path per process.
- The one-time parse blocks the host for ~175 ms (DeepSeek) / ~360 ms (Qwen)
  and costs +138 MB / +184 MB RSS; it is triggered at step start, never at
  plugin init, and only in meter-rendering processes.
- Per-delta work is a bounded encode: 0.3 ms for 1 KB, 1.2 ms for 4 KB.
- No blocking I/O on the event path after the first load (file read is async).
- All tokenizer work wrapped so an exception degrades to heuristic for that
  delta only.

## Validation

- Unit: for English, Chinese prose, code, and emoji samples, the incremental
  counter equals a full re-encode of the concatenated text (exact, 0 drift) for
  a stream split at every character boundary.
- Real turn: run one turn per model (deepseek-v4-flash, qwen3.8-27b,
  qwen3.8-flash-next, qwen4-35b-a3b), compare the step's tokenizer total against
  provider `tokens.output + reasoning`; expect equality or a small, explained
  delta (special tokens / gateway tokenizer revision).
- Regression: `bun run typecheck` and `bun test` pass; TUI renders the footer,
  subagent lines, cache/TTFT segments, and the update throttle still works.
- Manual: switch v1 host between model with tokenizer and model without; verify
  fallback numbers still appear and the meter never crashes.

## Rollout

1. Enable for `citos/deepseek-v4-flash` and the three Qwen models; validate each
   against provider counts across a few real turns.
2. If a model's ratio is unstable, drop just that model's mapping (or point it
   at its own pack-derived tokenizer) and leave the others on.
3. Keep the ability to disable everything by removing the `tokenizers` block.

## Risks

- Gateway model may not use the exact published DeepSeek tokenizer; validation
  step decides whether to keep it on.
- Qwen4's `ignore_merges` is a llama.cpp behavior that HF `tokenizers` does not
  model; the reference comparison matched on the test corpus, but a long piece
  that is itself a single vocab token could differ. Validation against provider
  counts decides; per-model fallback to the pack's own files is the escape.
- Per-delta BPE boundaries can over/under count without offsets; mitigated by
  the prefix-commit algorithm (exact in fuzz) and by the provider count as the
  final total.
- Local fork drifts from upstream; rebase notes required.
- Plugin load-by-path quirks on Windows/OpenCode 1.19.6; fallback is the npm
  spec.

## Decisions from the builder check

- v1 delta/full-update overlap: resolved with the per-part `seenLen`
  suffix-diff state machine above; reasoning full updates use the same path.
- Mid-stream tokenizer readiness: resolved by resolving before a part starts;
  no rewrite of already-recorded tokens, tracker stays append-only.
- Config merge: resolved as key-by-key merge with the code's real precedence
  (later source wins, global over project) and per-entry absolute path
  resolution.
- v1 calibration persistence: resolved as in-memory only for v1; not shared
  with the v2 ledger.
- Library: resolved as `@huggingface/tokenizers@0.2.0` after a spike.
  Load policy: lazy per model, only in meter-rendering processes (memory).

## Left to the builder

- Exact config key names and matching rules (proposal above is a starting
  point).
- Test harness details and sample corpus.
- Whether the v1 server process should also count exactly when
  `toastFallback` is on (the plan enables it only there).
