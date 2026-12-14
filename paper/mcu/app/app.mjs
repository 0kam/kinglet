// Written with Codex (OpenAI) and Claude (Anthropic) under the author's direction; see paper/README.md.
import {
  clockCommand, createLineDecoder, demoLines, formatMessage, languageChoices,
  parseCard, parseLine, setupRows, speciesNames, visibleHits,
} from "./parse.mjs";

const messages = {
  title: { en: "Kinglet board", ja: "Kinglet ボード" },
  pageLanguage: { en: "Page language", ja: "ページの言語" },
  english: { en: "English", ja: "英語" },
  japanese: { en: "Japanese", ja: "日本語" },
  scientific: { en: "Scientific", ja: "学名" },
  setupTab: { en: "Set up", ja: "セットアップ" },
  liveTab: { en: "Live", ja: "ライブ" },
  connect: { en: "Connect and set the clock", ja: "接続して時刻を設定" },
  setAgain: { en: "Set the clock again", ja: "時刻を再設定" },
  disconnect: { en: "Disconnect", ja: "切断" },
  unsupported: {
    en: "This browser has no Web Bluetooth. Use Chrome or Edge on a computer or an Android phone. No browser on iPhone or iPad can connect.",
    ja: "このブラウザーは Web Bluetooth に対応していません。パソコンまたは Android スマートフォンで Chrome か Edge をお使いください。iPhone や iPad では、どのブラウザーでも接続できません。",
  },
  noBoardChosen: {
    en: "No board was chosen. Bluetooth must be on to connect.",
    ja: "ボードが選択されませんでした。接続するには Bluetooth をオンにしてください。",
  },
  connecting: { en: "Connecting…", ja: "接続中…" },
  connected: { en: "Connected.", ja: "接続しました。" },
  disconnected: { en: "Disconnected.", ja: "切断しました。" },
  notConnected: { en: "No board connected.", ja: "ボードは接続されていません。" },
  failed: { en: "Failed: {reason}", ja: "失敗しました：{reason}" },
  clock: { en: "Clock", ja: "時計" },
  board: { en: "Board", ja: "ボード" },
  card: { en: "Card", ja: "カード" },
  waiting: { en: "Waiting · {value}", ja: "待機 · {value}" },
  ok: { en: "OK · {value}", ja: "正常 · {value}" },
  problem: { en: "! {value}", ja: "! {value}" },
  beforeDisconnect: { en: "{value} (before disconnecting)", ja: "{value}（切断前）" },
  clockWaiting: { en: "not set from this page", ja: "このページからは未設定" },
  clockSet: { en: "set at {clock} (this device's time)", ja: "{clock} に設定（この端末の時刻）" },
  clockFailed: { en: "write failed: {reason}", ja: "時刻の書き込みに失敗：{reason}" },
  clockWrong: { en: "this device's clock is wrong", ja: "この端末の時刻が正しくありません" },
  boardWaiting: { en: "no window received yet", ja: "まだウィンドウを受信していません" },
  boardOK: { en: "window {window}, board time {time}", ja: "ウィンドウ {window}、ボード時刻 {time}" },
  boardUntimed: { en: "window {window}, clock not set", ja: "ウィンドウ {window}、ボードの時刻は未設定" },
  boardSilent: {
    en: "no window for {seconds} s: is the board powered and the XIAO seated?",
    ja: "{seconds} 秒間ウィンドウを受信していません。ボードの電源と XIAO の取り付けを確認してください。",
  },
  boardNoTime: {
    en: "window {window}, but the board has no time: set the clock again",
    ja: "ウィンドウ {window}、ボードの時刻は未設定です。時刻を再設定してください。",
  },
  boardSkew: {
    en: "window {window}, board time {time}: differs from this device by {seconds} s; set the clock again",
    ja: "ウィンドウ {window}、ボード時刻 {time}。この端末の時刻と {seconds} 秒ずれています。時刻を再設定してください。",
  },
  cardWaiting: { en: "unknown", ja: "状態不明" },
  cardOff: { en: "not writing: no card, or a card error", ja: "書き込み停止：カードがないか、カードのエラーです" },
  cardAudio: {
    en: "writing to {session}: audio, embeddings, detections",
    ja: "{session} に音声、埋め込みベクトル、検出結果を書き込み中",
  },
  cardData: {
    en: "writing to {session}: embeddings, detections",
    ja: "{session} に埋め込みベクトル、検出結果を書き込み中",
  },
  recordingNote: {
    en: "The board records from power-on, and this page can be closed.",
    ja: "ボードは電源を入れた時から記録を続けるため、このページは閉じてかまいません。",
  },
  speciesLanguage: { en: "Species names", ja: "種名の表示" },
  setupLink: { en: "Go to set-up", ja: "セットアップへ" },
  windowTime: { en: "{time} · window {window}", ja: "{time} · ウィンドウ {window}" },
  windowUntimed: { en: "clock not set · window {window}", ja: "時刻未設定 · ウィンドウ {window}" },
  noHits: { en: "nothing at 0.1 or above", ja: "確率 0.1 以上の検出はありません" },
  demoStart: { en: "Demo without a board", ja: "ボードなしでデモを試す" },
  demoStop: { en: "Stop demo", ja: "デモを停止" },
  demoNote: { en: "The demo is showing made-up results.", ja: "デモでは架空の結果を表示しています。" },
  demoWindow: { en: "Demo · {value}", ja: "デモ · {value}" },
};

const $ = (id) => document.getElementById(id);
const encoder = new TextEncoder();
const serviceUUID = "6e400001-b5a3-f393-e0a9-e50e24dcca9e";
const writeUUID = "6e400002-b5a3-f393-e0a9-e50e24dcca9e";
const notifyUUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e";
const windows = [];
let names = {};
let demoCodes = null;
let board = {};
let demo = null;
let connection = null;
let message = navigator.bluetooth ? null : "unsupported";
let reason = "";

let savedPage, savedSpecies;
try {
  savedPage = localStorage.getItem("page-lang");
  savedSpecies = localStorage.getItem("lang");
} catch {}
function t(key, values) {
  const language = document.documentElement.lang;
  return formatMessage(messages[key][language], language, values);
}

function renderControls() {
  const connected = Boolean(connection?.device?.gatt.connected);
  $("connect").textContent = t(connected ? "setAgain" : "connect");
  $("connect").disabled = !navigator.bluetooth || Boolean(connection?.busy);
  $("disconnect").hidden = !connected;
  $("status").textContent = message ? t(message, { reason }) : "";
  $("live-state").textContent = t(connected ? "connected" : connection ? "connecting" : "notConnected");
  $("setup-link").hidden = connected;
  $("demo").textContent = t(demo ? "demoStop" : "demoStart");
  $("demo").disabled = connected || demoCodes === null;
  $("demo-note").hidden = !demo;
}

function renderRows() {
  const source = demo ?? board;
  for (const [id, status] of Object.entries(setupRows(source))) {
    const cell = $(`s-${id}`);
    const value = t(status.state, { value: t(status.key, status) });
    cell.className = status.state;
    cell.textContent = source.beforeDisconnect ? t("beforeDisconnect", { value }) : value;
  }
}

function windowElement(w) {
  const li = document.createElement("li");
  const when = li.appendChild(document.createElement("div"));
  when.className = "when";
  const heading = t(w.time ? "windowTime" : "windowUntimed", w);
  when.textContent = w.demo ? t("demoWindow", { value: heading }) : heading;

  const hits = visibleHits(w.top);
  for (const hit of hits) {
    const row = li.appendChild(document.createElement("div"));
    row.className = "hit";
    const label = row.appendChild(document.createElement("span"));
    const { primary, others } = speciesNames(names, hit.code, $("lang").value);
    label.textContent = primary;
    if (others.length) label.appendChild(document.createElement("small")).textContent = ` ${others.join(" · ")}`;
    row.appendChild(document.createElement("b")).textContent = hit.prob.toFixed(2);
  }
  if (!hits.length) {
    const none = li.appendChild(document.createElement("div"));
    none.className = "none";
    none.textContent = t("noHits");
  }
  return li;
}

function renderWindows() {
  $("windows").replaceChildren(...windows.map(windowElement));
}

function receiver(source) {
  const decodeLines = createLineDecoder();
  return (bytes) => {
    for (const line of decodeLines(bytes)) {
      const w = parseLine(line);
      if (w) {
        w.arrivedAt = performance.now();
        w.deviceTime = Date.now();
        w.demo = source === demo;
        source.lastWindow = w;
        source.checkedAt = w.arrivedAt;
        windows.unshift(w);
        $("windows").prepend(windowElement(w));
        if (windows.length > 200) {
          windows.pop();
          $("windows").lastElementChild.remove();
        }
      } else {
        const card = parseCard(line);
        if (!card) continue;
        source.card = card;
      }
      renderRows();
    }
  };
}

function stopDemo() {
  if (demo) clearInterval(demo.timer);
  demo = null;
}

$("demo").onclick = () => {
  if (demo) stopDemo();
  else {
    const source = {};
    demo = source;
    const feed = receiver(source);
    let window = 0;
    const step = () => {
      const bytes = encoder.encode(demoLines(window++, Date.now(), demoCodes));
      for (let i = 0; i < bytes.length; i += 20) feed(bytes.subarray(i, i + 20));
    };
    source.timer = setInterval(step, 5120);
    step();
  }
  renderControls();
  renderRows();
};

function disconnect(link, status, detail = "") {
  if (!link || connection !== link) return;
  connection = null;
  if (link.notify) link.notify.oncharacteristicvaluechanged = null;
  if (link.device) link.device.ongattserverdisconnected = null;
  if (link.timer != null) {
    clearInterval(link.timer);
    board.beforeDisconnect = true;
  }
  if (link.device?.gatt.connected) link.device.gatt.disconnect();
  message = status;
  reason = detail;
  renderControls();
  renderRows();
}

async function writeClock(link) {
  link.busy = true;
  renderControls();
  try {
    const clock = Date.now();
    const command = clockCommand(clock);
    if (command === null) {
      board.clock = { key: "clockWrong", state: "problem" };
    } else {
      await link.write.writeValueWithResponse(encoder.encode(command));
      if (connection !== link) return;
      board.clockWrittenAt = performance.now();
      board.clock = { key: "clockSet", state: "ok", clock };
    }
    message = "connected";
  } catch (error) {
    if (connection !== link) return;
    reason = error.message || error.name;
    board.clock = { key: "clockFailed", state: "problem", reason };
    message = "failed";
  }
  link.busy = false;
  renderControls();
  renderRows();
}

$("connect").onclick = async () => {
  if (!navigator.bluetooth || connection?.busy) return;
  if (connection) return writeClock(connection);
  const link = { busy: true };
  connection = link;
  message = "connecting";
  renderControls();
  try {
    link.device = await navigator.bluetooth.requestDevice({
      filters: [{ namePrefix: "Kinglet" }], optionalServices: [serviceUUID],
    });
    link.device.ongattserverdisconnected = () => disconnect(link, "disconnected");
    const server = await link.device.gatt.connect();
    if (connection !== link) return;
    stopDemo();
    board = { connectedSince: performance.now() };
    board.checkedAt = board.connectedSince;
    link.timer = setInterval(() => {
      board.checkedAt = performance.now();
      renderRows();
    }, 1000);
    renderControls();
    renderRows();

    const service = await server.getPrimaryService(serviceUUID);
    const notify = await service.getCharacteristic(notifyUUID);
    const write = await service.getCharacteristic(writeUUID);
    if (connection !== link) return;
    link.notify = notify;
    const feed = receiver(board);
    notify.oncharacteristicvaluechanged = (event) => {
      if (connection === link) feed(event.target.value);
    };
    await notify.startNotifications();
    if (connection !== link) return;
    link.write = write;
    await writeClock(link);
  } catch (error) {
    const noBoardChosen = !link.device && error.name === "NotFoundError";
    disconnect(link, noBoardChosen ? "noBoardChosen" : "failed", error.message || error.name);
  }
};
$("disconnect").onclick = () => disconnect(connection, "disconnected");

function renderLanguage() {
  const { page, species } = languageChoices(savedPage, savedSpecies);
  $("page-lang").value = document.documentElement.lang = page;
  $("lang").value = species;
  for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  renderControls();
  renderRows();
  renderWindows();
}

$("page-lang").onchange = () => {
  savedPage = $("page-lang").value;
  try { localStorage.setItem("page-lang", savedPage); } catch {}
  renderLanguage();
};
$("lang").onchange = () => {
  savedSpecies = $("lang").value;
  try { localStorage.setItem("lang", savedSpecies); } catch {}
  renderWindows();
};

function showView() {
  const current = location.hash === "#live" ? "live" : "setup";
  for (const id of ["setup", "live"]) {
    $(id).hidden = id !== current;
    const tab = $(`tab-${id}`);
    if (id === current) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
}

addEventListener("hashchange", showView);
showView();
renderLanguage();
names = await fetch("names.json").then((response) => response.json()).catch(() => ({}));
// Pick demo birds only after loading this kit's names. Offline regional kits have no Japan codes.
demoCodes = names.narfly2 ? [] : Object.keys(names).filter((id) => names[id].en && names[id].ja).slice(0, 4);
renderControls();
renderWindows();
