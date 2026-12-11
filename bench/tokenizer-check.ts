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
