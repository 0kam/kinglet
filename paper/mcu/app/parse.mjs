// Written with Claude (Anthropic) under the author's direction; see paper/README.md.
// The board's result lines, as the XIAO passes them on over Bluetooth in pieces of up to 20 bytes:
//   W,<window>,<unix ms or 0>,<code>:<probability x 1000>,...   (the five highest classes)
//   S,<session or -1>,<audio 0|1>   (card state after the window; -1: the board is not logging)

/** Collects pieces of text and hands every complete line to `onLine`. */
export function lineBuffer(onLine) {
  let rest = "";
  return (piece) => {
    const parts = (rest + piece).split("\n");
    rest = parts.pop();
    parts.forEach(onLine);
  };
}

/** "W,..." line -> {window, time (Date or null), top: [{code, prob}]}; null for any other line. */
export function parseLine(line) {
  const f = line.trim().split(",");
  if (f[0] !== "W" || f.length < 3 || !/^\d+$/.test(f[1]) || !/^\d+$/.test(f[2])) return null;
  const top = [];
  for (const item of f.slice(3)) {
    const m = /^(\w+):(\d+)$/.exec(item);
    if (!m) return null;
    top.push({ code: m[1], prob: Number(m[2]) / 1000 });
  }
  return { window: Number(f[1]), time: Number(f[2]) ? new Date(Number(f[2])) : null, top };
}

/** "S,..." line -> {session (number, or null while the board is not logging), audio}; null otherwise. */
export function parseCard(line) {
  const m = /^S,(-1|\d+),([01])$/.exec(line.trim());
  return m && { session: m[1] === "-1" ? null : Number(m[1]), audio: m[2] === "1" };
}
