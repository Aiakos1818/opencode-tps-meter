# Exact-Tokenizer TPS Counting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the live `chars/4` token estimate in `opencode-tps-meter` with the model's real BPE tokenizer for DeepSeek and the three Qwen models, while keeping provider-reported usage as the authoritative final total.

**Architecture:** A new `src/exactTokenizer.ts` module loads an HF `tokenizer.json` with the pure-JS `@huggingface/tokenizers` package and exposes an append-only, prefix-committing counter. The three existing counting sites (v1 TUI, v1 server, v2 meter) resolve a per-message model key through a new `tokenizers` config map and swap their per-part counter for the exact one. Loading is lazy per model and only in meter-rendering processes because each tokenizer costs 138-184 MB RSS.

**Tech Stack:** TypeScript 5.x, Bun, `bun:test`, `@huggingface/tokenizers@0.2.0`, OpenCode v1 plugin API 1.19.6.

**Spec:** `docs/superpowers/specs/2026-12-11-tps-exact-tokenizer-design.md`

## Global Constraints

- TypeScript strict mode; ESM imports use `.js` extensions; `bun:test` only.
- Never call `console.*` in plugin code (TUI log-leak rule); use the host `logger` where one exists.
- Never change the rate rules in `src/tracker.ts`: the opening chunk is total-only, `MIN_RATE_SPAN_MS` gates the first rate, and `correctedAverage` stays.
- Provider `output + reasoning` remains the settled total; exact counting only improves the live stream.
- Do not preload tokenizers at plugin init. Load on first use per model, cache per path.
- Exact counting is enabled only in: v1 TUI, v1 server when `toastFallback` is true, v2 TUI. v2 server and v1 non-toast stay heuristic.
- Tokenizer encode calls always pass `{ add_special_tokens: false }`.
- Fork lives at `D:\Tools\opencode-tps-meter`; upstream is `https://github.com/ChiR24/opencode-tps-meter.git` (MIT), cloned at depth 1.
- Bun: `D:\Tools\bun\bun.exe` (available on PATH as `bun` in the repo shell).

## Review Focus

- **Model switch or mixed models in one session (main + subagents):** every message/step must use the tokenizer resolved from its own `providerID`/`modelID`, never the previous message's.
- **Tokenizer file missing, unreadable or corrupt:** the meter must keep showing heuristic numbers, never throw into the host, and never write to stderr/stdout (TUI corruption).
- **Stream starts before the lazy load finishes:** that part stays heuristic, the next part uses exact, and recorded totals never go negative or jump backwards.
- **Very long unbroken run (no whitespace, e.g. a 10k-char CJK paragraph):** memory stays bounded and the total still equals a full encode; prefix-commit may not fire, but correctness holds.
- **v1 delta + full-part update for the same part:** text must be counted once (per-part state), including reasoning, which only arrives as full-part updates on v1.

---

### Task 0: Fork setup, dependency, baseline

**Files:**
- Move: `D:\Tools\otm-clone` → `D:\Tools\opencode-tps-meter` (keep the existing `docs/` folder)
- Modify: `package.json`, `bun.lock`

**Interfaces:**
- Produces: a working repo root at `D:\Tools\opencode-tps-meter` with `bun test` and `bun run build` green before any feature work.

- [ ] **Step 1: Move the clone into the fork path and keep the design docs**

Run (PowerShell):
```powershell
Move-Item "D:\Tools\opencode-tps-meter\docs" "D:\Tools\otm-clone\docs"
Remove-Item -Recurse -Force "D:\Tools\opencode-tps-meter"
Rename-Item "D:\Tools\otm-clone" "D:\Tools\opencode-tps-meter"
```

- [ ] **Step 2: Add the tokenizer dependency**

Run in `D:\Tools\opencode-tps-meter`:
```powershell
bun add @huggingface/tokenizers@0.2.0
```

Expected: `package.json` `dependencies` contains `"@huggingface/tokenizers": "^0.2.0"`; `bun.lock` updated.

- [ ] **Step 3: Verify the baseline**

Run:
```powershell
bun test
bun run typecheck
bun run build
```

Expected: all pass; `dist/index.mjs`, `dist/tui.mjs`, `dist/v2/server.mjs`, `dist/v2/tui.mjs` exist.

- [ ] **Step 4: Commit**

```powershell
git add package.json bun.lock
git commit -m "chore: set up fork and add @huggingface/tokenizers"
```

---

### Task 1: `tokenizers` configuration

**Files:**
- Modify: `src/types.ts` (Config; `MessageEvent.info`)
- Modify: `src/config.ts` (defaults, parsing, per-source absolute paths, merge)
- Test: `src/__tests__/config-tokenizers.test.ts`

**Interfaces:**
- Produces:
  - `Config.tokenizers: Record<string, string>`
  - `parseTokenizers(value: unknown, baseDir: string): Record<string, string>`
  - `MessageEvent.info.providerID?: string` and `MessageEvent.info.modelID?: string`

- [ ] **Step 1: Write the failing test**

```ts
import { describe, expect, it } from "bun:test";
import path from "path";
import { defaultConfig, parseTokenizers } from "../config.js";

describe("parseTokenizers", () => {
  it("resolves relative paths against the defining file's directory", () => {
    const base = path.join("D:", "cfg", ".opencode");
    expect(parseTokenizers({ "a/m": "./tok/a.json" }, base)).toEqual({
      "a/m": path.resolve(base, "./tok/a.json"),
    });
  });

  it("drops non-string and empty values without throwing", () => {
    expect(parseTokenizers({ a: 1, b: "", c: null, d: "x.json" }, "D:/cfg")).toEqual({
      d: path.resolve("D:/cfg", "x.json"),
    });
  });

  it("returns an empty map for non-objects", () => {
    expect(parseTokenizers(null, "D:/cfg")).toEqual({});
    expect(parseTokenizers(["x"], "D:/cfg")).toEqual({});
  });

  it("defaults to no tokenizers", () => {
    expect(defaultConfig.tokenizers).toEqual({});
  });
});
```

- [ ] **Step 2: Run it to verify it fails**

Run: `bun test src/__tests__/config-tokenizers.test.ts`
Expected: FAIL — `parseTokenizers` is not exported.

- [ ] **Step 3: Implement config support**

In `src/types.ts`:
- Add `tokenizers: Record<string, string>;` to `Config` with a comment: map of `providerID/modelID`, `modelID`, or suffix key → absolute `tokenizer.json` path.
- Add `providerID?: string; modelID?: string;` to `MessageEvent["properties"]["info"]`.

In `src/config.ts`:
- Add `tokenizers: {},` to `defaultConfig`.
- Export `parseTokenizers(value: unknown, baseDir: string): Record<string, string>`:
  - return `{}` unless `value` is a non-null, non-array object;
  - for each `[key, raw]` with non-empty string `key` and non-empty string `raw`, set `key` → `path.resolve(baseDir, raw)` (absolute `raw` passes through unchanged);
  - never throw.
- In `mergeConfig`, sanitize the map: `tokenizers: isTokenizers(partial.tokenizers) ? partial.tokenizers : defaults.tokenizers`, where `isTokenizers` accepts a non-null non-array object with all-string values.
- In `loadConfigSync`, replace the blind spreads with a helper that merges `tokenizers` key-by-key while resolving each source's relative paths against that source's directory:
  ```ts
  function applySource(
    merged: Partial<Config>,
    source: Partial<Config> | null,
    baseDir: string
  ): void {
    if (!source) return;
    const { tokenizers, ...rest } = source;
    Object.assign(merged, rest);
    if (tokenizers !== undefined) {
      merged.tokenizers = { ...(merged.tokenizers ?? {}), ...parseTokenizers(tokenizers, baseDir) };
    }
  }
  ```
  Apply in the existing order: project (`path.dirname(projectConfigPath)`), global (`path.dirname(globalConfigPath)`), env (`process.cwd()`), overrides (`process.cwd()`). Later sources still win, matching current behavior.

- [ ] **Step 4: Run the test to verify it passes**

Run: `bun test src/__tests__/config-tokenizers.test.ts`
Expected: PASS.

- [ ] **Step 5: Run the full suite and typecheck**

Run: `bun test && bun run typecheck`
Expected: PASS.

- [ ] **Step 6: Commit**

```powershell
git add src/types.ts src/config.ts src/__tests__/config-tokenizers.test.ts
git commit -m "feat(config): add per-model tokenizer map"
```

---

### Task 2: Exact tokenizer core

**Files:**
- Create: `src/exactTokenizer.ts`
- Create: `src/__tests__/fixtures/tiny-bpe/tokenizer.json`
- Create: `src/__tests__/fixtures/tiny-bpe/tokenizer_config.json`
- Test: `src/__tests__/exact-tokenizer.test.ts`

**Interfaces:**
- Produces:
  ```ts
  export interface ExactStreamCounter extends IncrementalCounter {
    readonly exact: boolean;
  }
  export function resolveTokenizerPath(
    tokenizers: Readonly<Record<string, string>> | undefined,
    providerID: string | undefined,
    modelID: string | undefined
  ): string | undefined;
  export async function loadTokenizer(path: string): Promise<{ encode(text: string): number[] } | null>;
  export function ensureTokenizerLoaded(path: string): Promise<void>;
  export function createStreamCounter(
    path: string | undefined,
    fallback: TokenizerAlgorithm
  ): ExactStreamCounter;
  export function createExactCounter(
    encode: (text: string) => number[]
  ): IncrementalCounter;
  ```
- Consumes: `IncrementalCounter`, `TokenizerAlgorithm`, `createIncrementalCounter` from `./tokenCounter.js`.

- [ ] **Step 1: Create the tiny fixture**

`src/__tests__/fixtures/tiny-bpe/tokenizer.json`:
```json
{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": { "type": "Whitespace" },
  "post_processor": null,
  "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": { "[UNK]": 0, "h": 1, "e": 2, "l": 3, "o": 4, "w": 5, "r": 6, "d": 7 }
  }
}
```

`src/__tests__/fixtures/tiny-bpe/tokenizer_config.json`:
```json
{ "tokenizer_class": "BertTokenizer", "unk_token": "[UNK]" }
```

- [ ] **Step 2: Write the failing tests**

```ts
import { describe, expect, it } from "bun:test";
import path from "path";
import {
  createExactCounter,
  createStreamCounter,
  ensureTokenizerLoaded,
  loadTokenizer,
  resolveTokenizerPath,
} from "../exactTokenizer.js";

const fakeIds = (text: string): number[] =>
  text.trim().length === 0 ? [] : text.trim().split(/\s+/).map((w) => w.length);

describe("resolveTokenizerPath", () => {
  const map = {
    "p/m": "/tok/exact.json",
    "m2": "/tok/model.json",
    "local-qwen4-35b-a3b/qwen4-35b-a3b": "/tok/qwen.json",
  };

  it("prefers provider/model, then model, then suffix", () => {
    expect(resolveTokenizerPath(map, "p", "m")).toBe("/tok/exact.json");
    expect(resolveTokenizerPath(map, "x", "m2")).toBe("/tok/model.json");
    expect(resolveTokenizerPath(map, "y", "Qwen4-35B-A3B")).toBe("/tok/qwen.json");
  });

  it("returns undefined with no match or no model", () => {
    expect(resolveTokenizerPath(map, "p", "nope")).toBeUndefined();
    expect(resolveTokenizerPath(map, "p", undefined)).toBeUndefined();
    expect(resolveTokenizerPath(undefined, "p", "m")).toBeUndefined();
  });
});

describe("exact counter", () => {
  it("matches a full encode for random chunk splits", () => {
    const texts = [
      "hello world this is a test",
      "a b c d e f g h i j",
      "one two three four five six seven eight nine ten",
    ];
    let seed = 7;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
    for (const text of texts) {
      const counter = createExactCounter(fakeIds);
      let i = 0;
      while (i < text.length) {
        const step = 1 + Math.floor(rnd() * 5);
        counter.add(text.slice(i, i + step));
        i += step;
      }
      expect(counter.total()).toBe(fakeIds(text).length);
    }
  });

  it("stays exact across the commit threshold", () => {
    const text = "word ".repeat(1000);
    const counter = createExactCounter(fakeIds);
    for (const ch of text) counter.add(ch);
    expect(counter.total()).toBe(1000);
  });
});

describe("loader", () => {
  it("loads a real tokenizer.json and becomes exact", async () => {
    const dir = path.join(import.meta.dir, "fixtures", "tiny-bpe");
    const file = path.join(dir, "tokenizer.json");
    expect(await loadTokenizer(file)).not.toBeNull();
    await ensureTokenizerLoaded(file);
    const exact = createStreamCounter(file, "heuristic");
    expect(exact.exact).toBe(true);
    expect(exact.total()).toBe(0);
  });

  it("falls back to the heuristic when the file is missing", async () => {
    await ensureTokenizerLoaded("/definitely/missing/tokenizer.json");
    expect(createStreamCounter("/definitely/missing/tokenizer.json", "heuristic").exact).toBe(false);
  });
});
```

- [ ] **Step 3: Run the test to verify it fails**

Run: `bun test src/__tests__/exact-tokenizer.test.ts`
Expected: FAIL — module/functions missing.

- [ ] **Step 4: Implement `src/exactTokenizer.ts`**

Required behavior:
- `resolveTokenizerPath` order: exact `provider/model` key, exact `modelID` key, then case-insensitive suffix match (`key === model` or `key.endsWith("/" + model)`), then `undefined`.
- `createExactCounter(encode: (text: string) => number[]): IncrementalCounter` is the pure prefix-commit counter:
  - state: `committed`, `buffer`, `total`;
  - `add(delta)`: append; `ids = encode(buffer)`; `total = committed + ids.length`; if `buffer.length > 2048`, `cut = buffer.length - 1024`, `prefixIds = encode(buffer.slice(0, cut))`, and if `ids` starts with `prefixIds`, set `committed += prefixIds.length`, `buffer = buffer.slice(cut)`, `total = committed + encode(buffer).length`; return `Math.max(0, total - previousTotal)`;
  - `total()`, `reset()`.
- Loader registry: `Map<string, { status: "loading" | "ready" | "failed"; encode?: (t: string) => number[] }>`.
- `loadTokenizer(file)`: `await fs.promises.readFile(file, "utf8")`, parse JSON; read `tokenizer_config.json` from the same directory if it exists (else `{}`); `new Tokenizer(json, config)` imported from `@huggingface/tokenizers`; return `{ encode: (t) => tok.encode(t, { add_special_tokens: false }).ids }`; any error returns `null`.
- `ensureTokenizerLoaded(path): Promise<void>`: if the registry already has `ready`/`failed`, return; if `loading`, return the in-flight promise; otherwise insert `loading` and await `loadTokenizer(path)`, storing `ready` or `failed`. Never throws and never logs.
- `createStreamCounter(path, fallback)`:
  - ready entry → `{ ...createExactCounter(entry.encode), exact: true }`;
  - otherwise, if `path` and no entry, `void ensureTokenizerLoaded(path)`, then return `{ ...createIncrementalCounter(fallback), exact: false }`.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `bun test src/__tests__/exact-tokenizer.test.ts && bun run typecheck`
Expected: PASS.

- [ ] **Step 6: Commit**

```powershell
git add src/exactTokenizer.ts src/__tests__/exact-tokenizer.test.ts src/__tests__/fixtures
git commit -m "feat(tokenizer): add exact prefix-commit counter and loader"
```

---

### Task 3: Wire the v1 TUI (the visible meter)

**Files:**
- Modify: `src/tui.tsx`

**Interfaces:**
- Consumes: `resolveTokenizerPath`, `createStreamCounter` from `./exactTokenizer.js`; `Config.tokenizers`.
- Produces: no new exports; behavior only.

- [ ] **Step 1: Add a per-message model cache**

Near `messageRoles`:
```ts
const messageModels = new Map<string, Map<string, { providerID?: string; modelID?: string }>>();
```

In the `message.updated` handler, immediately after `roleCache.set(info.id, info.role)`, cache:
```ts
if (info.providerID || info.modelID) {
  const models = messageModels.get(sessionId) ?? new Map<string, { providerID?: string; modelID?: string }>();
  messageModels.set(sessionId, models);
  models.set(info.id, { providerID: info.providerID, modelID: info.modelID });
}
```

Prefetch immediately after caching the model, so the load starts at message creation rather than at the first delta:
```ts
const path = resolveTokenizerPath(config.tokenizers, info.providerID, info.modelID);
if (path) void ensureTokenizerLoaded(path);
```
Delete the session entry in `resetSession` / `session.idle` cleanup alongside the other caches.

- [ ] **Step 2: Resolve a path per part and use the exact counter in the delta path**

Add:
```ts
function tokenizerPathFor(sessionId: string, messageId: string): string | undefined {
  const model = messageModels.get(sessionId)?.get(messageId);
  return resolveTokenizerPath(config.tokenizers, model?.providerID, model?.modelID);
}
```

In `rememberDeltaText`, replace `createIncrementalCounter(tokenizerAlgorithm)` with:
```ts
counter = createStreamCounter(tokenizerPathFor(sessionId, messageId), tokenizerAlgorithm);
```

- [ ] **Step 3: Use the exact counter in the full-part path**

In the `message.part.updated` handler, replace the `countTokenDifference(previousText, text)` / `tokenizer.count(text)` branch with a per-part counter stored beside the text:
```ts
const counterKey = `${cacheKey}:exact`;
let counter = sessionCache.get(counterKey) as IncrementalCounter | undefined;
if (typeof counter === "string" || counter === undefined) {
  counter = createStreamCounter(tokenizerPathFor(event.properties.sessionID, part.messageID), tokenizerAlgorithm);
  sessionCache.set(counterKey, counter);
}
let tokenCount: number;
if (previousText.length > 0 && text.startsWith(previousText)) {
  tokenCount = counter.add(text.slice(previousText.length));
} else {
  counter.reset();
  tokenCount = counter.add(text);
}
```

- [ ] **Step 4: Verify existing tests still pass**

Run: `bun test src/__tests__/tui.test.ts src/__tests__/v1-family.test.ts && bun run typecheck`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/tui.tsx
git commit -m "feat(tui): count v1 streams with the model tokenizer"
```

---

### Task 4: Wire the v1 server (toast path only)

**Files:**
- Modify: `src/index.ts`

**Interfaces:**
- Consumes: same helpers as Task 3.
- Produces: no new exports.

- [ ] **Step 1: Gate exact counting on `toastFallback`**

After `resolvedConfig` and `tokenizerAlgorithm`:
```ts
const exactTokenizers = resolvedConfig.toastFallback;
function tokenizerPathFor(sessionId: string, messageId: string): string | undefined {
  if (!exactTokenizers) return undefined;
  const model = messageModelCache.get(sessionId)?.get(messageId);
  return resolveTokenizerPath(resolvedConfig.tokenizers, model?.providerID, model?.modelID);
}
```

Add `const messageModelCache = new Map<string, Map<string, { providerID?: string; modelID?: string }>>();` next to `messageRoleCache`, populate it in `handleMessageUpdated` after the role cache (same code as Task 3, including the `ensureTokenizerLoaded` prefetch), and delete the session entry in `handleSessionIdle` and `cleanup()`.

- [ ] **Step 2: Use the exact counter in both paths**

- In `rememberDeltaText`, replace `createIncrementalCounter(tokenizerAlgorithm)` with `createStreamCounter(tokenizerPathFor(sessionId, messageId), tokenizerAlgorithm)`.
- In `handleMessagePartUpdated`'s full-part branch, mirror Task 3 Step 3 using a `${cacheKey}:exact` entry in the session cache and `counter.add(text.slice(previousText.length))` (reset + full add when the text is not a prefix extension).

- [ ] **Step 3: Verify**

Run: `bun test src/__tests__/integration.test.ts && bun run typecheck`
Expected: PASS (with `toastFallback` false, the existing tests see heuristic numbers unchanged).

- [ ] **Step 4: Commit**

```powershell
git add src/index.ts
git commit -m "feat(server): exact token counting for the toast path"
```

---

### Task 5: Wire the v2 meter

**Files:**
- Modify: `src/v2/types.ts` (`V2MeterHooks`)
- Modify: `src/v2/meter.ts`
- Modify: `src/v2/tui.tsx`, `src/v2/server.ts`

**Interfaces:**
- Produces: `V2MeterHooks.exactTokenizers?: boolean`
- Consumes: `resolveTokenizerPath`, `createStreamCounter`.

- [ ] **Step 1: Enable exact only in the v2 TUI**

In `src/v2/types.ts`, add `readonly exactTokenizers?: boolean;` to `V2MeterHooks`.
In `src/v2/tui.tsx`, pass `exactTokenizers: true` in the hooks object given to `createMeter`.
In `src/v2/server.ts`, leave `createMeter(config)` as-is (defaults to false).

- [ ] **Step 2: Track model per assistant message**

In `src/v2/meter.ts`:
```ts
const exactEnabled = hooks?.exactTokenizers === true;
const messageModels = new Map<string, Map<string, { providerID?: string; modelID?: string }>>();
```
In `handleStepStarted`, after `metrics.onStepStarted(...)`:
```ts
const model = event.data.model;
const models = messageModels.get(event.data.sessionID) ?? new Map<string, { providerID?: string; modelID?: string }>();
messageModels.set(event.data.sessionID, models);
models.set(event.data.assistantMessageID, {
  providerID: model?.providerID,
  modelID: model?.id,
});
```
Delete `messageModels.delete(sessionID)` in `resetSession` next to `streamText.delete(sessionID)` and `toolInputs.delete(sessionID)`.

- [ ] **Step 3: Resolve and count exactly**

Add:
```ts
function tokenizerPathFor(sessionID: string, messageID: string | undefined): string | undefined {
  if (!exactEnabled || !messageID) return undefined;
  const model = messageModels.get(sessionID)?.get(messageID);
  return resolveTokenizerPath(config.tokenizers, model?.providerID, model?.modelID);
}
```
- In `countDelta` (which already receives `sessionID` and `messageID`), replace `createIncrementalCounter(algorithm)` with `createStreamCounter(tokenizerPathFor(sessionID, messageID), algorithm)`.
- In `handleToolInput`, replace the counter creation with `createStreamCounter(tokenizerPathFor(sessionID, event.data.assistantMessageID), algorithm)`.
- In `handleStepStarted`, after storing the model, best-effort prefetch:
  ```ts
  if (exactEnabled) {
    const path = resolveTokenizerPath(config.tokenizers, model?.providerID, model?.id);
    if (path) void ensureTokenizerLoaded(path);
  }
  ```
  (v2 publishes `step.started` with the first output, so the step's first part may still use the heuristic; later parts use exact.)
- Bypass calibration for exact counters:
  - `const raw = countDelta(...);` then `recordTokens(sessionID, rawCounter.exact ? raw : metrics.scale(sessionID, raw), at)`. To get `exact` back from `countDelta`, change it to return `{ added, exact }` or have it return the counter's `exact` flag; keep the call sites in the two handlers.
  - Same for tool input.
  - When exact, do not call `metrics.scale` (so `stepHeuristicTokens` stays 0 and `calibrate` is a no-op at step end).

- [ ] **Step 4: Verify**

Run: `bun test src/__tests__/v2.test.ts src/__tests__/v2-family.test.ts && bun run typecheck`
Expected: PASS. Existing v2 tests expect heuristic behavior; because `createMeter(config)` has no hooks and the test configs have no `tokenizers`, all counters stay heuristic.

- [ ] **Step 5: Commit**

```powershell
git add src/v2/types.ts src/v2/meter.ts src/v2/tui.tsx src/v2/server.ts
git commit -m "feat(v2): exact token counting in the TUI meter"
```

---

### Task 6: Build, real-file validation, and docs

**Files:**
- Modify: `README.md`
- Create: `bench/tokenizer-check.ts`

**Interfaces:**
- Produces: a dev script that prints tokenizer counts for a string; README documents `tokenizers`.

- [ ] **Step 1: Add the validation script**

`bench/tokenizer-check.ts`:
```ts
import { loadTokenizer } from "../src/exactTokenizer.js";

const [file, ...rest] = process.argv.slice(2);
if (!file) {
  process.exit(1);
}
const loaded = await loadTokenizer(file);
if (!loaded) {
  process.exit(2);
}
const text = rest.join(" ");
console.log(text.length, loaded.encode(text).length);
```

- [ ] **Step 2: Validate the real files (local only)**

Run:
```powershell
bun bench/tokenizer-check.ts "D:/Tools/tokenizers/qwen3.8/tokenizer.json" "你好，世界。这是一个测试。"
bun bench/tokenizer-check.ts "D:/Tools/deepseek_v4_tokenizer/deepseek_v4_tokenizer/tokenizer.json" "你好，世界。这是一个测试。"
```

Expected: first line prints `7` for the Qwen count; the DeepSeek line loads and prints a positive count. Exit code 0.

- [ ] **Step 3: Document the config**

Add to `README.md` under Configuration, after the JSON example:
```md
### Exact tokenizers

Map a model to its HuggingFace `tokenizer.json` to make the live TPS count real
tokens instead of the character heuristic. Keys are `providerID/modelID`, a bare
`modelID`, or a case-insensitive model-ID suffix. Relative paths resolve against
the config file that declared them.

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

A model without a mapping keeps the heuristic. The first use of a model loads
its tokenizer lazily (~0.2-0.4 s and 140-180 MB RSS) in the TUI process only.
```

- [ ] **Step 4: Build and run the full suite**

Run:
```powershell
bun test
bun run typecheck
bun run build
```

Expected: PASS; all four `dist` entrypoints rebuilt.

- [ ] **Step 5: Commit**

```powershell
git add README.md bench/tokenizer-check.ts
git commit -m "docs: document exact tokenizer config"
```

---

### Task 7: Install locally and validate a real turn

**Files:**
- Modify: `C:\Users\Aiakos\.config\opencode\tps-meter.json`
- Modify: `C:\Users\Aiakos\.config\opencode\tui.json`
- Modify: `C:\Users\Aiakos\.config\opencode\opencode.jsonc`
- Backup: copy the three files to `C:\Users\Aiakos\.config\opencode\backup\2026-12-11-tps-exact\` first.

**Interfaces:**
- Consumes: the built `D:/Tools/opencode-tps-meter/dist`.

- [ ] **Step 1: Back up the current config**

```powershell
New-Item -ItemType Directory -Path "C:\Users\Aiakos\.config\opencode\backup\2026-12-11-tps-exact" -Force | Out-Null
Copy-Item "C:\Users\Aiakos\.config\opencode\tps-meter.json" "C:\Users\Aiakos\.config\opencode\tui.json" "C:\Users\Aiakos\.config\opencode\opencode.jsonc" "C:\Users\Aiakos\.config\opencode\backup\2026-12-11-tps-exact\"
```

- [ ] **Step 2: Add the tokenizer map**

Add to `C:\Users\Aiakos\.config\opencode\tps-meter.json`:
```json
"tokenizers": {
  "citos/deepseek-v4-flash": "D:/Tools/deepseek_v4_tokenizer/deepseek_v4_tokenizer/tokenizer.json",
  "local-qwen3.8-27b/qwen3.8-27b": "D:/Tools/tokenizers/qwen3.8/tokenizer.json",
  "local-qwen3.8-flash-next/qwen3.8-flash-next": "D:/Tools/tokenizers/qwen3.8/tokenizer.json",
  "local-qwen4-35b-a3b/qwen4-35b-a3b": "D:/Tools/tokenizers/qwen3.8/tokenizer.json"
}
```

- [ ] **Step 3: Point the plugin at the local build**

In `tui.json`, replace the string `"opencode-tps-meter@latest"` with `"file:///D:/Tools/opencode-tps-meter/dist"` and keep the npm spec as a comment line above it. Do the same in `opencode.jsonc`'s `plugin` array.

- [ ] **Step 4: Restart and verify the plugin loads**

Restart `opencode`, then run:
```powershell
opencode --version
```
Expected: `1.19.6`; the footer meter appears; no `failed to load plugin` in `C:\Users\Aiakos\.local\share\opencode\log\opencode.log`.

- [ ] **Step 5: Validate one real turn per model (manual)**

For each model (deepseek-v4-flash, qwen3.8-27b, qwen3.8-flash-next, qwen4-35b-a3b):
1. Select the model and send a Chinese prompt that produces at least ~100 tokens.
2. Watch the live total; at step end the settled total is provider-reported.
3. Expected: the live total is within a few tokens of the settled total (the old `chars/4` reading was 2-3x low for Chinese).

- [ ] **Step 6: Rollback check**

If the meter does not appear or the host logs a plugin error, restore the three files from the backup folder and restart. Report the failure instead of editing further.

- [ ] **Step 7: Commit any repo-side notes**

If validation changed the README or the config snippet, commit:
```powershell
git add README.md
git commit -m "docs: note validated tokenizer mappings"
```

---

## Self-Review

- Spec coverage: config map (Task 1), exact counter + loader (Task 2), all three counting sites (Tasks 3-5), tokenizer sources/mappings (Tasks 6-7), lazy-load/memory policy (Tasks 2, 5, 7), provider final unchanged (Global Constraints + Task 5), validation (Task 6 + 7).
- Step scan: each step names one action and one check; the counter body is spelled out because the algorithm is not inferable from the signature.
- Type consistency: `ExactStreamCounter.exact`, `resolveTokenizerPath(tokenizers, providerID, modelID)`, `createStreamCounter(path, fallback)`, `createExactCounter(encode)` are used identically in every task.
- Review Focus: model switch (Tasks 3-5 per-message caches), missing/corrupt file (Task 2 loader), load-before-ready (Task 2 + design), long unbroken run (Task 2 prefix-commit test), v1 delta/full dedupe (Task 3 Step 3).
- Proportion: code blocks are tests, signatures, and the one algorithm the spec fixes; no transcript of the plugin.
