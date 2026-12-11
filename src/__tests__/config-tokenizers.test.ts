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
