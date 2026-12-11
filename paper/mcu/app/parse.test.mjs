// Run: node parse.test.mjs
import assert from "node:assert/strict";
import { lineBuffer, parseCard, parseLine } from "./parse.mjs";

const lines = [];
const feed = lineBuffer((l) => lines.push(l));
const text = "W,7,1765432100123,narfly:912,other:40\nW,8,0,other:999\nW,9";
for (let i = 0; i < text.length; i += 20) feed(text.slice(i, i + 20)); // pieces as the XIAO sends them
assert.deepEqual(lines, ["W,7,1765432100123,narfly:912,other:40", "W,8,0,other:999"]); // "W,9" has no end yet
assert.deepEqual(parseLine(lines[0]), {
  window: 7, time: new Date(1765432100123), top: [{ code: "narfly", prob: 0.912 }, { code: "other", prob: 0.04 }],
});
assert.equal(parseLine(lines[1]).time, null);
for (const bad of ["", "T123", "W,x,0", "W,1,0,narfly", "W,1,0,narfly:0.9"]) assert.equal(parseLine(bad), null);
assert.deepEqual(parseCard("S,40,1"), { session: 40, audio: true });
assert.deepEqual(parseCard("S,-1,0\r"), { session: null, audio: false });
for (const bad of ["", "S,40", "S,x,1", "W,1,0,other:999"]) assert.equal(parseCard(bad), null);
console.log("ok");
