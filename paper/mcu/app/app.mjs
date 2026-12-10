// Written with Claude (Anthropic) under the author's direction; see paper/README.md.
// Web Bluetooth page for the Kinglet board (paper/mcu/xiao): sets the XIAO's clock and lists the
// board's results. Needs a browser with Web Bluetooth (Chrome or Edge; not Safari or Firefox).
import { lineBuffer, parseLine } from "./parse.mjs";

const NUS = (n) => `6e40000${n}-b5a3-f393-e0a9-e50e24dcca9e`; // Nordic UART Service UUIDs
const MIN_PROB = 0.1; // as the detections file on the card (BIRD_LOG_CSV_MIN_PROB)
const KEEP = 200; // windows kept on the page

const $ = (id) => document.getElementById(id);
const status = (text) => { $("status").textContent = text; };
const names = await fetch("names.json").then((r) => r.json()).catch(() => ({}));

function show(line) {
  const w = parseLine(line);
  if (!w) return;
  const li = document.createElement("li");
  const when = li.appendChild(document.createElement("div"));
  when.className = "when";
  when.textContent = `${w.time ? w.time.toLocaleString() : "clock not set"} · window ${w.window}`;
  const hits = w.top.filter((t) => t.code !== "other" && t.prob >= MIN_PROB);
  for (const t of hits) {
    const n = names[t.code] ?? {};
    const row = li.appendChild(document.createElement("div"));
    row.className = "hit";
    const name = row.appendChild(document.createElement("span"));
    name.textContent = `${n.ja || n.en || t.code} `;
    name.appendChild(document.createElement("small")).textContent = [n.ja && n.en, n.sci].filter(Boolean).join(" · ");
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
  device.ongattserverdisconnected = () => status("Disconnected.");
  status("Connecting…");
  const service = await (await device.gatt.connect()).getPrimaryService(NUS(1));
  const feed = lineBuffer(show);
  const text = new TextDecoder();
  const notify = await service.getCharacteristic(NUS(3));
  notify.oncharacteristicvaluechanged = (e) => feed(text.decode(e.target.value));
  await notify.startNotifications();
  await (await service.getCharacteristic(NUS(2))).writeValue(new TextEncoder().encode(`T${Date.now()}\n`));
  status("Connected; clock set. The next window appears within 6 s.");
}

$("connect").addEventListener("click", () => {
  if (!navigator.bluetooth) return status("This browser has no Web Bluetooth. Use Chrome or Edge.");
  connect().catch((e) => status(e.name === "NotFoundError" ? "" : `Failed: ${e.message}`));
});

// Demo: made-up lines through the same path as the Bluetooth pieces.
let demo = 0;
$("demo").addEventListener("click", () => {
  if (demo) return;
  status("Demo: made-up results, no board.");
  const feed = lineBuffer(show);
  const codes = Object.keys(names);
  let window = 0;
  const step = () => {
    const pick = () => codes[Math.floor(Math.random() * codes.length)] ?? "other";
    const p = Math.random() < 0.6 ? 500 + Math.floor(Math.random() * 500) : 20;
    const line = `W,${window++},${Date.now()},${pick()}:${p},${pick()}:${Math.floor(p / 4)},other:${1000 - p}\n`;
    for (let i = 0; i < line.length; i += 20) feed(line.slice(i, i + 20));
  };
  step();
  demo = setInterval(step, 5120);
});
