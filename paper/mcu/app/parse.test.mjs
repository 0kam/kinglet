// Written with Codex (OpenAI) and Claude (Anthropic) under the author's direction; see paper/README.md.
import assert from "node:assert/strict";
import {
  boardStatus, clockCommand, createLineDecoder, demoLines, formatMessage, languageChoices,
  parseCard, parseLine, setupRows, speciesNames, visibleHits,
} from "./parse.mjs";

const windowLine = "W,7,1765432100123,narfly:912,カラス:128,other:100,foo:99,bar:0";
const cardLine = "S,40,1";
const encoder = new TextEncoder();
const bytes = encoder.encode(`${windowLine}\n${cardLine}\nW,8`);
function checkChunks(chunks, label) {
  const decodeLines = createLineDecoder();
  assert.deepEqual(chunks.flatMap(decodeLines), [windowLine, cardLine], label);
  assert.deepEqual(decodeLines(encoder.encode("\n")), ["W,8"], label);
}
for (let split = 0; split <= bytes.length; split++) {
  const chunks = [new DataView(bytes.buffer, 0, split), new DataView(bytes.buffer, split)];
  checkChunks(chunks, `byte split ${split}`);
}
for (const size of [1, 20]) {
  const chunks = [];
  for (let i = 0; i < bytes.length; i += size) chunks.push(bytes.subarray(i, i + size));
  checkChunks(chunks, `chunk size ${size}`);
}

const decodeLines = createLineDecoder();
const limit = "𠮷".repeat(512);
assert.deepEqual(decodeLines(encoder.encode(limit)), []);
assert.deepEqual(decodeLines(encoder.encode(`\n${limit}x`)), [limit]);
assert.deepEqual(decodeLines(encoder.encode(`${cardLine}\n${limit}x\n${cardLine}\n`)), [cardLine]);

assert.deepEqual(parseLine(windowLine), {
  window: 7, time: new Date(1765432100123),
  top: [
    { code: "narfly", prob: 0.912 }, { code: "カラス", prob: 0.128 }, { code: "other", prob: 0.1 },
    { code: "foo", prob: 0.099 }, { code: "bar", prob: 0 },
  ],
});
const classes = "other:1000,a:100,b:99,c:1,d:0";
assert.equal(parseLine(`W,0,0,${classes}\r`).time, null);
assert.equal(parseLine(`W,4294967295,1,${classes}`).window, 4294967295);
for (const bad of [
  "", "T123", "W,1,0", "W,1,0,a:500,b:0,c:0,d:0", `W,1,0,${classes},e:0`,
  `W,x,0,${classes}`, `W,4294967296,0,${classes}`, `W,1,-1,${classes}`, `W,1,8640000000000001,${classes}`,
  ...[":1", "a", "a:", "a:0.9", "a:-1", "a:1001", "a:1:2", "a:20 "].map((item) => `W,1,0,b:0,c:0,d:0,e:0,${item}`),
]) assert.equal(parseLine(bad), null, bad);

assert.deepEqual(parseCard(cardLine), { session: 40, audio: true });
assert.deepEqual(parseCard("S,0,0"), { session: 0, audio: false });
assert.deepEqual(parseCard("S,-1,0\r"), { session: null, audio: false });
for (const bad of ["", windowLine, "S,40", "S,,1", "S,x,1", "S,10000,0", "S,-2,1", "S,4,2", "S,4,1,0"]) {
  assert.equal(parseCard(bad), null, bad);
}

assert.deepEqual(boardStatus(20000, null, null, null), { key: "boardWaiting", state: "waiting" });
assert.deepEqual(boardStatus(12000, 0, null, null), { key: "boardWaiting", state: "waiting" });
assert.deepEqual(boardStatus(12001, 0, null, null), { key: "boardSilent", state: "problem", seconds: 12 });
const deviceTime = 1765432100123;
const last = { window: 7, time: new Date(deviceTime - 1000), arrivedAt: 20000, deviceTime };
const ok = { key: "boardOK", state: "ok", window: 7, time: last.time };
assert.deepEqual(boardStatus(20000, 0, 0, last), ok);
assert.deepEqual(boardStatus(32000, 0, 0, last), ok);
assert.deepEqual(boardStatus(34000, 0, 0, last), { key: "boardSilent", state: "problem", seconds: 14 });
const noTime = { ...last, time: null };
const waiting = { key: "boardUntimed", state: "waiting", window: 7 };
assert.deepEqual(boardStatus(20000, 0, null, noTime), waiting);
assert.deepEqual(boardStatus(21000, 0, 8000, noTime), waiting);
assert.deepEqual(boardStatus(20000, 0, 7999, noTime), { key: "boardNoTime", state: "problem", window: 7 });
for (const offset of [-10000, 10000, -11100, 11100]) {
  const time = new Date(deviceTime + offset);
  const result = boardStatus(22000, 0, 0, { ...last, time });
  assert.deepEqual(result, Math.abs(offset) === 10000 ? { ...ok, time }
    : { key: "boardSkew", state: "problem", window: 7, time, seconds: 11 });
}

assert.equal(clockCommand(1599999999999), null);
assert.equal(clockCommand(1600000000000), "T1600000000000\n");
assert.deepEqual(setupRows({}), {
  clock: { key: "clockWaiting", state: "waiting" },
  board: { key: "boardWaiting", state: "waiting" },
  card: { key: "cardWaiting", state: "waiting" },
});
const clock = { key: "clockSet", state: "ok", clock: deviceTime };
const source = { checkedAt: 20000, connectedSince: 0, clockWrittenAt: 1000, clock, lastWindow: last };
assert.deepEqual(setupRows({ ...source, card: parseCard(cardLine) }), {
  clock, board: ok,
  card: { key: "cardAudio", state: "ok", session: 40 },
});
assert.deepEqual(setupRows({ card: parseCard("S,0,0") }).card, { key: "cardData", state: "ok", session: 0 });
assert.deepEqual(setupRows({ card: parseCard("S,-1,1") }).card, { key: "cardOff", state: "problem" });

assert.deepEqual(languageChoices(null, null), { page: "en", species: "en" });
assert.deepEqual(languageChoices("ja", null), { page: "ja", species: "ja" });
assert.deepEqual(languageChoices("en", "sci"), { page: "en", species: "sci" });
assert.deepEqual(languageChoices("ja", "xx"), { page: "ja", species: "ja" });
assert.deepEqual(languageChoices("sci", "ja"), { page: "en", species: "ja" });

const bird = { ja: "イワヒバリ", en: "Alpine Accentor", sci: "Prunella collaris" };
assert.deepEqual(speciesNames({ alpacc1: bird }, "alpacc1", "ja"), { primary: bird.ja, others: [bird.en, bird.sci] });
assert.deepEqual(speciesNames({ alpacc1: bird }, "alpacc1", "sci"), { primary: bird.sci, others: [bird.ja, bird.en] });
assert.deepEqual(speciesNames({ a: { ...bird, ja: "" } }, "a", "ja"), { primary: bird.en, others: [bird.sci] });
assert.deepEqual(speciesNames({ a: { sci: bird.sci } }, "a", "ja"), { primary: bird.sci, others: [] });
assert.deepEqual(speciesNames({ a: { ja: bird.ja } }, "a", "en"), { primary: "a", others: [bird.ja] });
assert.deepEqual(speciesNames({}, "unknown", "ja"), { primary: "unknown", others: [] });

assert.deepEqual(visibleHits(parseLine(`W,1,0,${classes}`).top), [{ code: "a", prob: 0.1 }]);
assert.deepEqual(visibleHits([{ code: "other", prob: 1 }, { code: "a", prob: 0.099 }]), []);
const midnight = new Date(2026, 0, 2, 0, 4, 5);
for (const language of ["en", "ja"]) {
  assert.equal(formatMessage("{clock}", language, { clock: midnight.getTime() }), "00:04:05");
  assert.equal(formatMessage("{time}", language, { time: midnight }), midnight.toLocaleString(language));
}
assert.equal(formatMessage("{session} · {window}", "en", { session: 1, window: 3 }), "KL0001 · 3");
assert.equal(formatMessage("Failed: {reason}", "en", { reason: "{session} unavailable" }), "Failed: {session} unavailable");

const demoHits = [];
for (let i = 0; i < 4; i++) {
  const [window, card, end] = demoLines(i, midnight.getTime()).split("\n");
  const parsed = parseLine(window);
  assert.equal(parsed.window, i);
  assert.deepEqual(parsed.time, midnight);
  assert.deepEqual(parseCard(card), { session: 0, audio: true });
  assert.equal(end, "");
  demoHits.push(visibleHits(parsed.top).length);
}
assert.deepEqual(demoHits, [2, 0, 1, 2]);

const ids = ["k0123456789", "k1111111111", "k2222222222", "k3333333333"];
const sample = parseLine(demoLines(0, midnight.getTime(), ids).split("\n")[0]);
assert.deepEqual(sample.top.map((hit) => hit.code), [ids[0], ids[1], "other", ids[2], ids[3]]);

console.log("ok");
