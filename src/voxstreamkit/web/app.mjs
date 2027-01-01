import {Results, RATE, waitForOutput} from "./session.mjs";
import {upload, live} from "./audio.mjs";
import {signal, plot} from "./visuals.mjs";
import {LiveTranslation} from "./translation.mjs";
import {SpeechPlayer} from "./speech.mjs";
import {soundPanel} from "./sound-panel.mjs";
import {plugins} from "./audio-plugins.mjs";

const $ = id => document.getElementById(id);
const wave = signal($("wave"));
const chart = plot($("chart"), $("chartHint"), $("point"));
let data = new Results("mic");
let active = null, health = null, toastTimer, page = 0;
const fmt = ms => ms == null ? "—" : ms.toFixed(1);
const pad = n => String(n).padStart(2, "0");
const clock = ms => pad(Math.floor(ms / 60000)) + ":" + pad(Math.floor(ms / 1000) % 60);
const show = (id, enabled) => { $(id).hidden = !enabled; };
const value = (id, text) => { $(id).textContent = text; };
function notify(text) {
  clearTimeout(toastTimer);
  value("toast", text);
  show("toast", true);
  toastTimer = setTimeout(() => show("toast", false), 2400);
}

const translation = new LiveTranslation(({text, pending, failed, waiting, draft, elapsed, history = 0}) => {
  const output = $("translation");
  const follow = output.scrollHeight - output.clientHeight - output.scrollTop < 40;
  const previousHeight = output.scrollHeight;
  const prepended = output.textContent && text.endsWith(output.textContent);
  show("translation", !!text);
  show("translationEmpty", !text);
  if (output.textContent !== text) value("translation", text);
  if (follow) output.scrollTop = output.scrollHeight;
  else if (prepended) output.scrollTop += output.scrollHeight - previousHeight;
  value("translationHint", failed ? "翻译暂时不可用，原文仍会更新" :
    pending ? "正在翻译已确认的原文…" : "原文确认后，译文会在这里更新");
  value("translationStatus", pending ? "翻译中" : failed ? "翻译失败" : waiting ? "等待下文" :
    draft ? "暂译" : history ? "当前句已译" : text ? "已同步" : "等待确认");
  value("historyPending", history ? `历史待补 ${history} 段` : "");
  show("historyPending", !!history);
  $("translationStatus").title = draft ? "未完句的译文会随原文补充而更新" : "";
  $("translationStatus").dataset.state = failed ? "failed" : pending ? "pending" : text ? "ready" : "";
  value("translationTime", elapsed == null ? "" : "本次翻译 " + Math.round(elapsed) + " ms");
  show("retryTranslation", !!failed);
  $("copyTranslation").disabled = $("downloadTranslation").disabled = !text || !!history || !!failed;
});

const speech = new SpeechPlayer(event => {
  if (event.phase === "fallback") notify("临时音色已过期，已改用预设音色继续朗读");
  if (event.phase === "first") {
    value("speechTime", event.receivedAt < event.committed ? "语音首包已预取" :
      "语音首包 " + Math.round(event.at - event.committed) + " ms");
    show("speechTime", true);
  }
  if (event.phase === "error") {
    if (active) active.speechFailed = true;
    notify("本句朗读失败，字幕继续更新");
  }
}, {natural:true});
const sound = soundPanel(speech, () => active, notify);
translation.onCommit = span => speech.enqueue(speech.voices.mark(span));
translation.fullSpeech = speech.natural;
translation.onPrepare = (span, signal, question) => speech.prepare(speech.voices.mark(span), signal, question);
translation.speechBusy = () => speech.running;
translation.planSpeech = (...args) => speech.plan(...args);
$("playMode").onchange = () => {
  const natural = $("playMode").value === "natural";
  if (speech.natural === natural) return;
  // Invalidate private previews and refresh only the uncommitted request.
  // Everything already enqueued owns its original playback policy.
  speech.setNatural(natural);
  translation.setFullSpeech(natural);
  notify(natural ? "下一句起完整翻译，按 1.00× 播放" :
    "下一句起按积压调整译文长度和语速，最高 1.90×");
};
translation.onLanguageChange = () => {
  show("speechTime", false);
  return speech.switchLanguage();
};
translation.onReset = () => {
  speech.reset();
  show("speechTime", false);
};
function stopSpeech() {
  translation.spoken = false;
  translation.clearForecast();
  speech.disable();
  sound.display();
  $("speak").setAttribute("aria-pressed", "false");
  $("speak").title = "朗读新定稿的译文";
  show("speechTime", false);
}
$("speak").onclick = async () => {
  if (speech.context) return stopSpeech();
  try {
    await speech.enable();
    if (!speech.context) return;
    sound.display();
    translation.spoken = true;
    $("speak").setAttribute("aria-pressed", "true");
    $("speak").title = "关闭朗读";
    notify(speech.natural ? "完整译文按顺序原速播放。使用麦克风时建议佩戴耳机" :
      "已启用自适应追赶。使用麦克风时建议佩戴耳机");
  } catch {
    stopSpeech();
    notify("无法开启语音播放，请检查音频设备中的译音输出");
  }
};

function switchLanguage() {
  const target = $("target").value;
  if (!target) stopSpeech();
  document.querySelector("main").classList.toggle("bilingual", !!target);
  show("translationPanel", !!target);
  value("resultTitle", target ? "原文" : "转写结果");
  value("targetName", health?.translation_targets?.[target] ?? "");
  $("translation").lang = target;
  $("translation").scrollTop = $("translation").scrollHeight;
  translation.switchTarget(target, data.confirmed, !active || !!active.inputDone);
}

function setLanguages(targets = {}) {
  const select = $("target");
  const key = JSON.stringify(targets);
  if (select.dataset.languages === key) return;
  const previous = select.value;
  const codes = Object.keys(targets);
  select.dataset.languages = key;
  select.replaceChildren(new Option("仅原文", ""));
  for (const code of codes) select.add(new Option("译为" + targets[code], code));
  select.value = codes.includes(previous) ? previous : (targets.zh ? "zh" : codes[0] ?? "");
  show("language", !!codes.length);
  switchLanguage();
}

async function checkService() {
  try {
    const response = await fetch("./health", {signal:AbortSignal.timeout(4500), cache:"no-store"});
    if (!response.ok) throw new Error("offline");
    health = await response.json();
    translation.useDrafts = !!health.m4_translation;
    translation.experimentalScheduling = !!health.experimental_mt_scheduling;
    translation.useContext = !!health.m4_translation;
    show("speak", !!health.tts);
    show("followOptions", !!health.tts?.follow_voice);
    speech.parallel = Math.min(2, health.tts?.capacity ?? 1);
    if (!health.tts && speech.context) stopSpeech();
    setLanguages(health.translation_targets);
    const engine = health.backend.split("+")[0].split("/").join(" · ").toUpperCase();
    value("backend", engine);
    value("cadence", "预览 " + health.chunk_ms + " ms　 确认 " + health.commit_ms + " ms");
    $("backend").title = health.backend;
    value("service", "服务在线");
    $("service").dataset.state = "ok";
  } catch {
    value("service", "服务离线");
    $("service").dataset.state = "bad";
  }
}

function timer(ms) {
  value("time", clock(ms));
  value("fraction", "." + Math.floor(ms / 100) % 10);
  const percent = active?.length ? Math.min(100, 100 * ms / active.length) : 0;
  $("progress").style.width = percent + "%";
}

function state(label, mode = "busy") {
  value("state", label);
  $("deck").dataset.mode = mode;
  wave.live(mode === "live");
  if (mode !== "live" || active?.results.mode !== "mic") show("inputLevel", false);
  for (const id of ["record", "upload", "example"]) show(id, !active);
  show("stop", !!active?.stop && mode === "live");
  show("cancel", !!active);
  $("settings").disabled = !!active;
}

function render() {
  const {rounds, confirmed, draft, first, total, uploaded} = data;
  const transcript = $("transcript");
  const follow = transcript.scrollHeight - transcript.clientHeight - transcript.scrollTop < 40;
  const hasText = !!(confirmed || draft);
  show("transcript", hasText);
  show("empty", !hasText);
  value("confirmed", confirmed);
  value("preview", draft);
  if (follow) transcript.scrollTop = transcript.scrollHeight;
  $("copy").disabled = $("download").disabled = !confirmed;
  $("clear").disabled = !!active || (!hasText && !rounds.length && $("deck").dataset.mode === "idle");
  value("count", Array.from(confirmed + draft).length + " 字");
  value("roundCount", rounds.length + " 轮");
  value("origin", uploaded ? "请求首字" : "首字延迟");
  $("first").classList.toggle("blank", first == null);
  $("first").title = uploaded ? "从上传请求发出计时" : "从检测到开口计时";
  value("first", first == null ? "—" : Math.round(first));
  value("last", fmt(rounds.at(-1)?.compute));
  value("mean", fmt(rounds.length ? total / rounds.length : null));
  chart(rounds);
  if ($("history").open) historyPage();
}

function clear() {
  data = new Results("mic");
  translation.reset();
  value("error", "");
  show("error", false);
  value("source", "");
  value("empty-label", "开始录音或上传音频，转写内容将在这里显示");
  state("等待输入", "idle");
  timer(0);
  render();
}

function finish(job, label, mode, message = "") {
  if (job !== active) return;
  if (mode !== "done") {
    speech.reset();
    translation.cancel();
  }
  active = null;
  data.draft = "";
  timer(data.duration);
  state(label, mode);
  value("empty-label", label === "转写完成" ? "本次没有识别到文字" : "可以重新录音或上传音频");
  value("error", message);
  show("error", !!message);
  render();
}

const failures = {
  NotAllowedError:"麦克风权限未开启，请在浏览器的网站设置中允许访问后重试。",
  NotFoundError:"未找到麦克风，请连接设备或上传音频。",
  OverconstrainedError:"选择的麦克风不可用，请切换至系统默认设备。",
  NotReadableError:"麦克风不可用，请检查设备或系统权限。",
  EncodingError:"无法解码这个文件，请选择有效的 WAV、MP3 或浏览器支持的音频。",
  "No free ASR session":"识别服务繁忙，请稍后再试。",
  "Recognition failed":"服务端识别失败，请重试或检查服务日志。",
  "Idle timeout":"会话空闲时间过长，请重新开始。",
  "Failed to fetch":"无法访问服务，请检查网络后重试。",
};

async function start(mode, file) {
  if (active) return;
  const controller = new AbortController();
  const results = new Results(mode, Number($("threshold").value));
  const job = {
    results, signal:controller.signal, fusion:$("fusion").value,
    silenceMs:Number($("silenceMs").value), silenceDb:Number($("threshold").value),
    microphone:sound.settings(), playback:speech, plugins,
    followVoice:!!(health?.tts?.follow_voice && speech.context && $("followVoice").value),
    state: (text, style) => { if (active === job) state(text, style); },
    input(rms) {
      if (active !== job) return;
      wave.meter(rms);
      if (mode === "mic") sound.level(rms);
      timer(results.samples * 1000 / RATE);
    },
    update(event) {
      if (active !== job) return;
      results.update(event, performance.now());
      if (event.speaker) speech.voices.update(event.speaker);
      if (event.idle) return;
      if (event.type === "done") speech.finishInput();
      if (results.uploaded) timer(results.duration);
      if (event.type !== "ready") render();
      const quietMs = mode === "mic" && job.silenceMs ? results.quietMs : 0;
      translation.update(results.confirmed, event.type === "done", results.draft,
        event.endpoint === "silence", quietMs);
    },
    cancel() {
      controller.abort();
      finish(job, "已取消", "idle");
    },
  };
  data = results;
  translation.reset();
  active = job;
  page = 0;
  value("error", "");
  show("error", false);
  value("source", file?.name || (mode === "mic" ? "麦克风" : "FLEURS · 普通话"));
  value("empty-label", mode === "mic" ? "等待语音输入…" : "正在识别音频…");
  value("stop-label", mode === "mic" ? "停止录音" : "停止播放");
  state("准备中");
  timer(0);
  render();
  try {
    if (file) await upload(job, file, health?.max_upload_bytes ?? 32 * 1024 ** 2);
    else await live(job);
    job.inputDone = true;
    await waitForOutput(job, translation, speech);
    const warnings = [];
    if (results.limited) warnings.push("部分轮次触及模型输出上限，请核对转写结果。");
    if (translation.failed.size) warnings.push("部分译文未完成，请重试翻译。");
    if (job.speechFailed) warnings.push("部分译文朗读失败，请核对字幕。");
    finish(job, "转写完成", "done", warnings.join(""));
  } catch (error) {
    if (controller.signal.aborted) return;
    const reason = failures[error.name] || failures[error.message] || error.message;
    finish(job, "转写中断", "error", reason);
    checkService();
  }
}

function save(filename, text) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], {type:"text/plain;charset=utf-8"}));
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 2000);
}

const columns = row => [row.index, row.end, row.phase, fmt(row.compute), fmt(row.lag)];
const PAGE = 10;
function historyPage() {
  const {rounds, first, firstConfirmed, uploaded} = data;
  const total = Math.max(1, Math.ceil(rounds.length / PAGE));
  const origin = uploaded ? "从上传请求发出计时" : "从检测到开口计时";
  value("summary", origin + "　首字 " + fmt(first) + " ms　首次确认 " + fmt(firstConfirmed) + " ms");
  value("lagTitle", uploaded ? "返回间隔" : "收发耗时");
  value("page", (page + 1) + " / " + total);
  $("prev").disabled = !page;
  $("next").disabled = page + 1 >= total;
  $("csv").disabled = !rounds.length;
  show("noRows", !rounds.length);
  const table = document.createDocumentFragment();
  const end = rounds.length - page * PAGE;
  for (const row of rounds.slice(Math.max(0, end - PAGE), end).reverse()) {
    const tr = document.createElement("tr");
    const cells = columns(row);
    cells[1] = clock(row.end) + "." + String(Math.floor(row.end % 1000)).padStart(3, "0");
    for (const [i, text] of cells.entries()) {
      const td = document.createElement("td");
      td.textContent = text + (i >= 3 && text !== "—" ? " ms" : "");
      tr.append(td);
    }
    table.append(tr);
  }
  $("rows").replaceChildren(table);
}
$("details").onclick = () => { page = 0; historyPage(); $("history").showModal(); };
$("prev").onclick = () => { page--; historyPage(); };
$("next").onclick = () => { page++; historyPage(); };
$("csv").onclick = () => {
  const names = ["轮次","音频位置_ms","阶段","计算耗时_ms", $("lagTitle").textContent + "_ms"];
  save("voxstreamkit-rounds.csv", "\uFEFF" + [names,...data.rounds.map(columns)].map(r => r.join(",")).join("\r\n"));
};
$("explain").onclick = () => $("timing").showModal();
$("settings").onclick = () => $("options").showModal();
for (const button of document.querySelectorAll("[data-close]")) {
  button.onclick = () => button.closest("dialog").close();
}
for (const dialog of document.querySelectorAll("dialog")) {
  dialog.addEventListener("click", e => {
    const rect = dialog.getBoundingClientRect();
    if (e.target === dialog && (e.clientX < rect.left || e.clientX > rect.right ||
        e.clientY < rect.top || e.clientY > rect.bottom)) dialog.close();
  });
}
async function copy(text, success) {
  try {
    await navigator.clipboard.writeText(text);
    notify(success);
  } catch { notify("无法访问剪贴板，请手动选择文字复制"); }
}
$("target").onchange = switchLanguage;
$("retryTranslation").onclick = () => translation.run();
$("copy").onclick = () => copy(data.confirmed, "已复制确认文字");
$("copyTranslation").onclick = () => copy(translation.text, "已复制译文");
$("downloadTranslation").onclick = () => save("voxstreamkit-" + translation.target + ".txt", translation.text);
$("download").onclick = () => save("voxstreamkit-transcript.txt", data.confirmed);
$("clear").onclick = clear;
$("record").onclick = () => start("mic");
$("stop").onclick = () => active?.stop?.();
$("cancel").onclick = () => active?.cancel();
$("example").onclick = () => start("example");
$("upload").onclick = () => $("file").click();
$("file").onchange = () => {
  const file = $("file").files[0];
  $("file").value = "";
  if (file) start("file", file);
};
window.addEventListener("dragover", e => {
  e.preventDefault();
  if (!active && e.dataTransfer.types.includes("Files")) $("deck").classList.add("dragging");
});
window.addEventListener("dragleave", e => {
  if (!e.relatedTarget) $("deck").classList.remove("dragging");
});
window.addEventListener("drop", e => {
  e.preventDefault();
  $("deck").classList.remove("dragging");
  if (document.querySelector("dialog[open]")) return;
  if (active) return notify("请先结束当前转写");
  if (e.dataTransfer.files.length !== 1) return notify("请一次上传一个音频文件");
  start("file", e.dataTransfer.files[0]);
});
window.addEventListener("pagehide", () => { active?.cancel(); stopSpeech(); });
clear();
checkService();
setInterval(() => { if (!document.hidden) checkService(); }, 15000);
