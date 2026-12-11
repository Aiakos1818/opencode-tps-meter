/**
 * Exact token counting from a model's HuggingFace `tokenizer.json`.
 *
 * The meter's live rate needs a per-delta token count before the provider
 * reports usage. A character heuristic is wrong for Chinese and drifts across
 * chunk boundaries; this module encodes the model's real BPE tokens instead.
 *
 * Counting is append-only and bounded: an uncommitted buffer is re-encoded on
 * each delta, and once it grows past `COMMIT_THRESHOLD` the prefix before the
 * retained tail is committed when its ids are a prefix of the buffer's ids
 * (token-stable). That keeps per-delta work at a few KB without token offsets.
 *
 * @module exactTokenizer
 */

import * as fs from "fs";
import * as path from "path";
import { Tokenizer as HFTokenizer } from "@huggingface/tokenizers";
import type { IncrementalCounter, TokenizerAlgorithm } from "./tokenCounter.js";
import { createIncrementalCounter } from "./tokenCounter.js";

/** An incremental counter that may be backed by a real tokenizer. */
export interface ExactStreamCounter extends IncrementalCounter {
  /** True when this counter encodes the model's real tokens. */
  readonly exact: boolean;
}

interface TokenizerEntry {
  status: "loading" | "ready" | "failed";
  encode?: (text: string) => number[];
  promise?: Promise<void>;
}

/** One entry per canonical tokenizer path, shared by every part in the process. */
const registry = new Map<string, TokenizerEntry>();

/** Re-encode the buffer only while it stays small; commit past this size. */
const COMMIT_THRESHOLD = 2048;
/** Text kept uncommitted so a token spanning the commit point can still merge. */
const COMMIT_TAIL = 1024;

/**
 * Finds the tokenizer path for a model.
 *
 * Order: exact `providerID/modelID`, exact `modelID`, then a case-insensitive
 * model-ID suffix (`key === model` or `key.endsWith("/" + model)`).
 */
export function resolveTokenizerPath(
  tokenizers: Readonly<Record<string, string>> | undefined,
  providerID: string | undefined,
  modelID: string | undefined
): string | undefined {
  if (!tokenizers || !modelID) {
    return undefined;
  }
  if (providerID) {
    const exact = tokenizers[`${providerID}/${modelID}`];
    if (exact) {
      return exact;
    }
  }
  const byModel = tokenizers[modelID];
  if (byModel) {
    return byModel;
  }
  const lower = modelID.toLowerCase();
  for (const [key, value] of Object.entries(tokenizers)) {
    if (key.toLowerCase().endsWith(`/${lower}`)) {
      return value;
    }
  }
  return undefined;
}

function startsWithIds(ids: number[], prefix: number[]): boolean {
  if (prefix.length > ids.length) {
    return false;
  }
  for (let i = 0; i < prefix.length; i++) {
    if (ids[i] !== prefix[i]) {
      return false;
    }
  }
  return true;
}

/**
 * Creates the pure prefix-commit counter. Exposed for tests and for the loader
 * to bind a real encoder to.
 */
export function createExactCounter(
  encode: (text: string) => number[],
  fallback: TokenizerAlgorithm = "heuristic"
): IncrementalCounter {
  let committed = 0;
  let buffer = "";
  let total = 0;
  /** Set once the encoder throws; every later delta uses the heuristic. */
  let fallbackCounter: IncrementalCounter | null = null;

  return {
    add(delta: string): number {
      if (fallbackCounter) {
        return fallbackCounter.add(delta);
      }
      if (!delta) {
        return 0;
      }
      const previous = total;
      buffer += delta;

      try {
        const ids = encode(buffer);
        total = committed + ids.length;

        if (buffer.length > COMMIT_THRESHOLD) {
          const cut = buffer.length - COMMIT_TAIL;
          const prefixIds = encode(buffer.slice(0, cut));
          if (startsWithIds(ids, prefixIds)) {
            committed += prefixIds.length;
            buffer = buffer.slice(cut);
            total = committed + encode(buffer).length;
          }
        }
      } catch {
        // A third-party tokenizer must never throw into the host's event
        // dispatch (that corrupts the TUI). Degrade this part to the heuristic.
        fallbackCounter = createIncrementalCounter(fallback);
        return fallbackCounter.add(delta);
      }

      const added = total - previous;
      return added > 0 ? added : 0;
    },
    total: () => (fallbackCounter ? fallbackCounter.total() : total),
    reset() {
      fallbackCounter = null;
      committed = 0;
      buffer = "";
      total = 0;
    },
  };
}

/**
 * Loads a `tokenizer.json` (and its optional sibling `tokenizer_config.json`).
 * Returns null on any error so the caller can fall back to the heuristic.
 */
export async function loadTokenizer(
  file: string
): Promise<{ encode(text: string): number[] } | null> {
  try {
    const json = JSON.parse(await fs.promises.readFile(file, "utf8"));
    const configPath = path.join(path.dirname(file), "tokenizer_config.json");
    let config: object = {};
    try {
      config = JSON.parse(await fs.promises.readFile(configPath, "utf8"));
    } catch {
      config = {};
    }
    const tokenizer = new HFTokenizer(json, config);
    return {
      encode: (text: string) => tokenizer.encode(text, { add_special_tokens: false }).ids,
    };
  } catch {
    return null;
  }
}

/**
 * Loads one tokenizer once per path per process. Never throws; a failure marks
 * the path as failed for the process lifetime (no retry, no console output).
 */
export function ensureTokenizerLoaded(file: string): Promise<void> {
  const existing = registry.get(file);
  if (existing) {
    return existing.promise ?? Promise.resolve();
  }

  const entry: TokenizerEntry = { status: "loading" };
  entry.promise = loadTokenizer(file).then((loaded) => {
    if (loaded) {
      entry.status = "ready";
      entry.encode = loaded.encode;
    } else {
      entry.status = "failed";
    }
  });
  registry.set(file, entry);
  return entry.promise;
}

/**
 * Returns a per-part stream counter. When the model's tokenizer is already
 * loaded it encodes real tokens; otherwise it returns the heuristic counter and
 * starts the load so the next part can use the exact one.
 */
export function createStreamCounter(
  file: string | undefined,
  fallback: TokenizerAlgorithm
): ExactStreamCounter {
  if (file) {
    const entry = registry.get(file);
    if (entry?.status === "ready" && entry.encode) {
      return { ...createExactCounter(entry.encode, fallback), exact: true };
    }
    if (!entry) {
      void ensureTokenizerLoaded(file);
    }
  }
  return { ...createIncrementalCounter(fallback), exact: false };
}
