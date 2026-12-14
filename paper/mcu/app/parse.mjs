// Written with Codex (OpenAI) and Claude (Anthropic) under the author's direction; see paper/README.md.

export function createLineDecoder() {
  const decoder = new TextDecoder();
  let line = "";
  let length = 0;
  return (bytes) => {
    const lines = [];
    for (const char of decoder.decode(bytes, { stream: true })) {
      if (char === "\n") {
        if (line !== null) lines.push(line);
        line = "";
        length = 0;
      } else if (line !== null) {
        length++;
        line = length > 512 ? null : line + char;
      }
    }
    return lines;
  };
}

export function parseLine(line) {
  const [kind, index, ms, ...classes] = line.replace(/\r$/, "").split(",");
  if (kind !== "W" || classes.length !== 5 || !/^\d+$/.test(index) || !/^\d+$/.test(ms)) return null;
  const window = Number(index);
  const time = new Date(Number(ms));
  if (window > 0xffffffff || Number.isNaN(time.getTime())) return null;

  const top = [];
  for (const item of classes) {
    const match = /^([\p{L}\p{N}_]+):(\d+)$/u.exec(item);
    if (!match || Number(match[2]) > 1000) return null;
    top.push({ code: match[1], prob: Number(match[2]) / 1000 });
  }
  return { window, time: time.getTime() === 0 ? null : time, top };
}

export function parseCard(line) {
  const match = /^S,(-1|\d{1,4}),([01])\r?$/.exec(line);
  if (!match) return null;
  return { session: match[1] === "-1" ? null : Number(match[1]), audio: match[2] === "1" };
}

export function clockCommand(time) {
  return time < 1600000000000 ? null : `T${time}\n`;
}

export function boardStatus(now, connectedSince, clockWrittenAt, lastWindow) {
  if (connectedSince !== null) {
    const silence = now - (lastWindow?.arrivedAt ?? connectedSince);
    if (now - connectedSince > 12000 && silence > 12000) {
      return { key: "boardSilent", state: "problem", seconds: Math.floor(silence / 1000) };
    }
  }
  if (!lastWindow) return { key: "boardWaiting", state: "waiting" };
  const { window, time, arrivedAt } = lastWindow;
  if (time === null) {
    if (clockWrittenAt !== null && arrivedAt - clockWrittenAt > 12000) {
      return { key: "boardNoTime", state: "problem", window };
    }
    return { key: "boardUntimed", state: "waiting", window };
  }
  const skew = Math.abs(time.getTime() - lastWindow.deviceTime);
  if (skew > 10000) {
    return { key: "boardSkew", state: "problem", window, time, seconds: Math.round(skew / 1000) };
  }
  return { key: "boardOK", state: "ok", window, time };
}

export function setupRows({ checkedAt, connectedSince = null, clockWrittenAt = null, clock, lastWindow, card }) {
  let cardRow = { key: "cardWaiting", state: "waiting" };
  if (card) {
    if (card.session === null) cardRow = { key: "cardOff", state: "problem" };
    else cardRow = { key: card.audio ? "cardAudio" : "cardData", state: "ok", session: card.session };
  }
  return {
    clock: clock ?? { key: "clockWaiting", state: "waiting" },
    board: boardStatus(checkedAt, connectedSince, clockWrittenAt, lastWindow),
    card: cardRow,
  };
}

const nameLanguages = ["ja", "en", "sci"];

export function languageChoices(savedPage, savedSpecies) {
  const page = ["ja", "en"].includes(savedPage) ? savedPage : "en";
  return { page, species: nameLanguages.includes(savedSpecies) ? savedSpecies : page };
}

export function speciesNames(names, code, language) {
  const entry = names[code] ?? {};
  const primary = entry[language] || entry.en || entry.sci || code;
  const others = nameLanguages.map((lang) => entry[lang]).filter((name) => name && name !== primary);
  return { primary, others };
}

export function visibleHits(top) {
  return top.filter(({ code, prob }) => code !== "other" && prob >= 0.1);
}

export function formatMessage(template, language, values = {}) {
  return template.replace(/\{(\w+)\}/g, (_, field) => {
    const value = values[field];
    if (field === "time") return new Date(value).toLocaleString(language);
    if (field === "clock") {
      return new Date(value).toLocaleTimeString(language, {
        hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
      });
    }
    if (field === "session") return `KL${String(value).padStart(4, "0")}`;
    return String(value);
  });
}

const demoClasses = [
  "narfly2:637,alpacc1:204,other:60,ancmur:42,amewig:18",
  "other:902,amewig:47,narfly2:26,ancmur:15,alpacc1:10",
  "amewig:731,other:142,ancmur:56,narfly2:39,alpacc1:12",
];

export function demoLines(window, time, codes = []) {
  let classes = demoClasses[window % demoClasses.length];
  if (codes.length >= 4) {
    const replacements = { narfly2: codes[0], alpacc1: codes[1], ancmur: codes[2], amewig: codes[3] };
    classes = classes.replace(/\w+(?=:)/g, (code) => replacements[code] ?? code);
  }
  return `W,${window},${time},${classes}\nS,0,1\n`;
}
