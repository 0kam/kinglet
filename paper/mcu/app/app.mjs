// Written with Claude (Anthropic) under the author's direction; see paper/README.md.
// Web Bluetooth page for the Kinglet board (paper/mcu/xiao): sets the XIAO's clock and lists the
// board's results. Needs a browser with Web Bluetooth (Chrome or Edge; not Safari or Firefox).
import { lineBuffer, parseCard, parseLine } from "./parse.mjs";

const NUS = (n) => `6e40000${n}-b5a3-f393-e0a9-e50e24dcca9e`; // Nordic UART Service UUIDs
const MIN_PROB = 0.1; // as the detections file on the card (BIRD_LOG_CSV_MIN_PROB)
const KEEP = 200; // windows kept on the page

const $ = (id) => document.getElementById(id);
const status = (text) => { $("status").textContent = text; };
const names = await fetch("names.json").then((r) => r.json()).catch(() => ({}));

const set = (id, text, cls = "") => { $(id).textContent = text; $(id).className = cls; };

// Species names: the language chosen on the page first, the other names small beside it.
const LANGS = ["ja", "en", "sci"];
function label(el) {
  const n = names[el.dataset.code] ?? {};
  const first = $("lang").value;
  const rest = LANGS.filter((l) => l !== first && n[l] && n[l] !== n[first]);
  el.textContent = `${n[first] || n.en || n.sci || el.dataset.code} `;
  el.appendChild(document.createElement("small")).textContent = rest.map((l) => n[l]).join(" · ");
}
try { $("lang").value = localStorage.getItem("lang") ?? (navigator.language.startsWith("ja") ? "ja" : "en"); } catch {}
$("lang").addEventListener("change", () => {
  try { localStorage.setItem("lang", $("lang").value); } catch {}
  document.querySelectorAll("[data-code]").forEach(label);
});

function show(line) {
  const card = parseCard(line);
  if (card) {
    const kept = `${card.audio ? "audio, " : ""}embeddings, detections`;
    const dir = `KL${String(card.session).padStart(4, "0")}`;
    if (card.session === null) set("s-card", "NOT recording: no card, or a card error", "bad");
    else set("s-card", `recording to ${dir}: ${kept}`, "ok");
    return;
  }
  const w = parseLine(line);
  if (!w) return;
  if (w.time) set("s-board", `window ${w.window}, board time ${w.time.toLocaleString()}`, "ok");
  else set("s-board", `window ${w.window}, without a time yet`);
  const li = document.createElement("li");
  const when = li.appendChild(document.createElement("div"));
  when.className = "when";
  when.textContent = `${w.time ? w.time.toLocaleString() : "clock not set"} · window ${w.window}`;
  const hits = w.top.filter((t) => t.code !== "other" && t.prob >= MIN_PROB);
  for (const t of hits) {
    const row = li.appendChild(document.createElement("div"));
    row.className = "hit";
    const name = row.appendChild(document.createElement("span"));
    name.dataset.code = t.code;
    label(name);
    row.appendChild(document.createElement("b")).textContent = t.prob.toFixed(2);
  }
  if (!hits.length) {
    const none = li.appendChild(document.createElement("div"));
    none.className = "none";
    none.textContent = `nothing at ${MIN_PROB} or above`;
  }
  $("windows").prepend(li);
  while ($("windows").children.length > KEEP) $("windows").lastChild.remove();
}

async function connect() {
  const device = await navigator.bluetooth.requestDevice({
    filters: [{ namePrefix: "Kinglet" }], optionalServices: [NUS(1)],
  });
  // Properties, not addEventListener: a second Connect gets the same objects back from the
  // browser, and added listeners would show every window once per Connect.
  device.ongattserverdisconnected = () => { status("Disconnected."); $("disconnect").hidden = true; };
  status("Connecting…");
  const service = await (await device.gatt.connect()).getPrimaryService(NUS(1));
  const feed = lineBuffer(show);
  const text = new TextDecoder();
  const notify = await service.getCharacteristic(NUS(3));
  notify.oncharacteristicvaluechanged = (e) => feed(text.decode(e.target.value));
  await notify.startNotifications();
  await (await service.getCharacteristic(NUS(2))).writeValue(new TextEncoder().encode(`T${Date.now()}\n`));
  set("s-clock", `set to this device's time at ${new Date().toLocaleTimeString()}`, "ok");
  status("Connected. The next window appears within 6 s.");
  $("disconnect").hidden = false;
  $("disconnect").onclick = () => device.gatt.disconnect();
}

$("connect").addEventListener("click", () => {
  if (!navigator.bluetooth) return status("This browser has no Web Bluetooth. Use Chrome or Edge.");
  connect().catch((e) => status(e.name === "NotFoundError" ? "" : `Failed: ${e.message}`));
});

// Demo: made-up lines through the same path as the Bluetooth pieces.
let demo = 0;
$("demo").addEventListener("click", () => {
  if (demo) return;
  $("demo").textContent = "Demo running: made-up results, no board";
  const feed = lineBuffer(show);
  const codes = Object.keys(names);
  let window = 0;
  const step = () => {
    const pick = () => codes[Math.floor(Math.random() * codes.length)] ?? "other";
    const p = Math.random() < 0.6 ? 500 + Math.floor(Math.random() * 500) : 20;
    const line = `W,${window++},${Date.now()},${pick()}:${p},${pick()}:${Math.floor(p / 4)},other:${1000 - p}\n`;
    for (let i = 0; i < line.length; i += 20) feed(line.slice(i, i + 20));
    feed("S,0,1\n");
  };
  step();
  demo = setInterval(step, 5120);
});

// Two views of one page: #setup (default) and #live.
const view = () => {
  const live = location.hash === "#live";
  $("setup").hidden = live;
  $("live").hidden = !live;
  $("tab-setup").className = live ? "" : "on";
  $("tab-live").className = live ? "on" : "";
};
addEventListener("hashchange", view);
view();
