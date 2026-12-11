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

describe("encoder failure", () => {
  it("degrades instead of throwing when the encoder fails", () => {
    let calls = 0;
    const flaky = (text: string): number[] => {
      calls++;
      if (calls > 1) throw new Error("boom");
      return text.length === 0 ? [] : text.split("").map(() => 1);
    };
    const counter = createExactCounter(flaky, "heuristic");
    expect(() => counter.add("abcd")).not.toThrow();
    expect(() => counter.add("efgh")).not.toThrow();
    expect(counter.total()).toBeGreaterThan(0);
  });
});
