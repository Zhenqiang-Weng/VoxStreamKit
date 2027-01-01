import {checkInput, checkOutput, dbfs} from "./devices.mjs";

const $ = id => document.getElementById(id);
const levelText = n => (n <= -72 ? "≤−72" : n) + " dBFS";

function choices(select, devices, kind, label, selected) {
  select.length = 1;
  for (const device of devices) {
    if (device.kind !== kind || !device.deviceId || device.deviceId === "default") continue;
    select.add(new Option(device.label || label + " " + select.length, device.deviceId));
  }
  if (selected && !Array.from(select.options).some(o => o.value === selected)) {
    // Never silently route a private stream to a different device.
    select.add(new Option("原设备已断开", selected));
    select.lastElementChild.disabled = true;
  }
  select.value = selected;
}

export function soundPanel(player, active, notify) {
  const dialog = $("sound"), input = $("device"), output = $("outputDevice");
  const nativeOutput = !!globalThis.AudioContext?.prototype.setSinkId;
  let checking, stopTimer, generation = 0, lastLevel = 0;
  const settings = () => ({
    deviceId:input.value, echo:$("echo").checked,
    denoise:$("denoise").checked, gain:$("autoGain").checked,
  });

  function info(text, error = false) {
    $("soundInfo").textContent = text;
    $("soundInfo").toggleAttribute("data-error", error);
  }

  function setLevel(n) {
    $("micMeter").value = n ?? -72;
    $("micDB").textContent = n == null ? "— dBFS" : levelText(n);
  }

  function stopCheck() {
    clearTimeout(stopTimer);
    checking?.abort();
    checking = null;
    $("micTest").textContent = "测试拾音";
    $("outputTest").disabled = false;
    setLevel(null);
  }

  async function refresh() {
    const request = ++generation;
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      if (request !== generation) return;
      choices(input, devices, "audioinput", "麦克风", input.value);
      if (nativeOutput) choices(output, devices, "audiooutput", "输出设备", player.sink);
      if (player.sink && output.selectedOptions[0]?.disabled) {
        if (player.context && !player.paused) {
          await player.pause(true);
          notify("译音输出设备已断开。请在音频设备中重新选择，然后继续播放");
        }
        info("输出设备不可用，请重新选择。", true);
      }
    } catch { info("暂时无法读取设备列表。可先测试拾音并允许麦克风访问。", true); }
  }

  $("soundSettings").onclick = () => {
    $("microphoneOptions").disabled = !!active();
    $("micHelp").textContent = active() ? "本次输入结束后可更换麦克风。输出设备和译音音量现在就能调整。" :
      "测试持续 10 秒，仅在本机检测电平。关闭窗口即停止。";
    output.disabled = !nativeOutput;
    $("micTest").disabled = !navigator.mediaDevices?.getUserMedia;
    info(nativeOutput ? "授权麦克风后可查看更多输入和输出设备。" : "当前浏览器使用系统默认输出。");
    dialog.showModal();
    refresh();
  };
  dialog.addEventListener("close", stopCheck);
  window.addEventListener("pagehide", stopCheck);
  navigator.mediaDevices?.addEventListener("devicechange", () => {
    if (dialog.open || player.sink) refresh();
  });
  $("microphoneOptions").onchange = () => {
    if (checking) { stopCheck(); info("拾音设置已更改，请重新测试。"); }
  };
  $("micTest").onclick = async () => {
    if (checking) {
      stopCheck();
      info("测试已停止。");
      return;
    }
    const {signal} = checking = new AbortController();
    $("micTest").textContent = "停止测试";
    info("请允许浏览器访问麦克风。");
    try {
      await checkInput(signal, settings(), actual => {
        refresh();
        const echo = actual.echoCancellation == null ? "" : actual.echoCancellation ?
          "设备回声消除已开启。" : "设备回声消除已关闭。";
        info("请说话，观察电平变化。" + echo);
        stopTimer = setTimeout(() => { stopCheck(); info("拾音测试已完成。"); }, 10000);
      }, setLevel, () => { stopCheck(); info("输入设备已断开。", true); });
    } catch (e) {
      if (!signal.aborted) {
        stopCheck();
        info(e.name === "NotAllowedError" ? "未获麦克风权限，请在浏览器中允许访问。" :
          "麦克风不可用，请检查设备或改选系统默认设备。", true);
      }
    }
  };

  output.onchange = async () => {
    stopCheck();
    output.disabled = true;
    try {
      await player.setOutput(output.value);
      info("已选择译音输出设备。");
    } catch {
      output.value = player.sink;
      info("无法使用此输出设备，保留原设置。", true);
    } finally { output.disabled = !nativeOutput; }
  };
  $("speechVolume").oninput = event => {
    player.setVolume(event.target.valueAsNumber / 100);
    $("volumeText").textContent = event.target.value + "%";
  };
  $("outputTest").onclick = async () => {
    stopCheck();
    if (!player.volume) return info("译音音量为 0，请先调高音量。");
    const {signal} = checking = new AbortController();
    $("outputTest").disabled = true;
    info("正在播放提示音…");
    try {
      await checkOutput(signal, player.sink, player.volume);
      if (!signal.aborted) info("提示音播放结束。");
    } catch {
      if (!signal.aborted) info("播放失败，请检查输出设备。", true);
    } finally { if (!signal.aborted) stopCheck(); }
  };

  function display() {
    $("playback").hidden = !player.context;
    if (!player.context) return;
    const {count, buffered, remaining, playing} = player.playback;
    const status = player.paused ? "已暂停" : count ? "待播 " + count + " 句" : "等待译文";
    $("queueStatus").textContent = count ?
      status + " · 缓存 " + buffered.toFixed(1) + " 秒 · 约余 " + Math.ceil(remaining) + " 秒" : status;
    $("queueStatus").title = playing?.text ?? "剩余时间按说话人和语言估算，包含正在播放的部分";
    $("pauseSpeech").textContent = player.paused ? "继续" : "暂停";
    $("pauseSpeech").setAttribute("aria-pressed", String(!!player.paused));
    $("pauseSpeech").disabled = !player.paused && !count;
  }
  $("pauseSpeech").onclick = async () => {
    try {
      await player.pause(!player.paused);
      display();
    } catch { notify("无法切换播放状态，请检查音频设备"); }
  };
  // UI updates run independently of audio scheduling, including when paused.
  setInterval(() => { if (player.context && !document.hidden) display(); }, 400);
  return {
    settings, display,
    level(rms) {
      const now = performance.now();
      if (now - lastLevel < 100) return;
      lastLevel = now;
      const n = dbfs(rms);
      $("inputLevel").hidden = false;
      $("inputLevel").textContent = levelText(n);
      if (dialog.open) setLevel(n);
    },
  };
}
