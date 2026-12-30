// Seal complete sentences once. Only the unfinished suffix changes between confirmations.
// Count Unicode code points so the server's 120-character limit also holds for emoji.
export function nextSpan(text) {
  let span = "", count = 0;
  for (const char of text) {
    span += char;
    count++;
    if (/[。！？!?\n]/u.test(char) ||
        (char === "." && (!text[span.length] || /\s/u.test(text[span.length]))) ||
        (count >= 48 && /[，,；;、\s]/u.test(char)) || count === 96) {
      return {span, sealed:true};
    }
  }
  return {span, sealed:false};
}

async function request(text, target, signal, draft) {
  const response = await fetch("./v1/text/translations", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify({text, target_language:target, draft}), signal,
  });
  if (!response.ok) throw new Error("Translation failed");
  const result = await response.json();
  if (result.target_language !== target || !result.text) throw new Error("Invalid translation");
  return result.text;
}

export class LiveTranslation {
  constructor(render, translate = request) {
    this.render = render;
    this.translate = translate;
    this.spans = [];
    this.source = "";
    this.failed = new Set();
  }

  reset(target = this.target) {
    this.spans = [];
    this.source = "";
    return this.switchTarget(target, "", false);
  }

  switchTarget(target, confirmed = this.source, final = this.final) {
    this.controller?.abort();
    this.controller = null;
    this.target = target;
    this.elapsed = null;
    this.failed.clear();
    this.text = "";
    if (!target) {
      this.render({text:""});
      return;
    }
    this.setSource(confirmed, final);
    // Restore only exact hits when switching back, never an old incomplete
    // fragment of a sentence that grew while another language was active.
    for (const item of this.spans) {
      if (item.replies.get(target)?.end !== item.end) item.replies.delete(target);
    }
    // Everything before the last usable sentence is background work. A very
    // short unfinished suffix can wait for context without hiding that sentence.
    const last = this.spans.length - 1 - Number(this.waiting);
    this.liveFrom = Math.max(0, this.spans.findLastIndex(
      (item, index) => index <= last && /[\p{L}\p{N}]/u.test(item.span)));
    return this.run();
  }

  setSource(confirmed, final) {
    // Keep only unchanged spans on a correction. Extending the open span keeps
    // its identity so that an in-flight response can still serve as a draft.
    if (!confirmed.startsWith(this.source)) {
      this.spans = this.spans.slice(0, this.spans.findIndex(
        item => confirmed.slice(item.start, item.end) !== item.span));
    }
    const tail = this.spans.at(-1);
    let start = tail?.end ?? 0;
    if (tail && !tail.sealed) {
      this.spans.pop();
      start = tail.start;
    }
    while (start < confirmed.length) {
      const {span, sealed} = nextSpan(confirmed.slice(start));
      const item = start === tail?.start ? tail : {start, replies:new Map()};
      const end = start + span.length;
      Object.assign(item, {span, end, sealed});
      this.spans.push(item);
      start = end;
    }
    this.source = confirmed;
    this.final = final;
    const last = this.spans.at(-1);
    this.waiting = !!last && !last.sealed && !final && Array.from(last.span.trim()).length < 4;
  }

  update(confirmed, final = false) {
    if (!this.target || (confirmed === this.source && (!final || this.final))) return;
    if (!confirmed.startsWith(this.source)) return this.switchTarget(this.target, confirmed, final);
    this.setSource(confirmed, final);
    // Coalesce changes while a request runs. Never queue a batch of history
    // requests ahead of the next live confirmation on the shared worker.
    if (this.controller) {
      this.publish();
      return;
    }
    return this.run();
  }

  publish() {
    const separator = ["zh", "ja"].includes(this.target) ? "" : " ";
    let live, background, gap = false, text = "", history = 0, latestEnd = 0;
    for (const [index, item] of this.spans.entries()) {
      const reply = item.replies.get(this.target);
      const needsTranslation = !reply || reply.end !== item.end || (reply.speculative && this.final);
      if (needsTranslation && !(this.waiting && item === this.spans.at(-1))) {
        if (index < this.liveFrom) {
          history++;
          if (!this.failed.has(item)) background = item;
        } else if (!this.failed.has(item) && (!live || history)) {
          // While filling gaps, prefer the newest live sentence even if
          // several arrived during one request. Otherwise preserve FIFO.
          live = item;
        }
      }
      if (!reply) {
        if (text) gap = true;
        continue;
      }
      if (reply.text) {
        if (gap) text += "\n…\n";
        else if (text && !/^\p{P}/u.test(reply.text)) text += separator;
        text += reply.text;
        gap = false;
      }
      latestEnd = reply.end;
    }
    this.text = text;
    this.render({
      text, latestEnd, history, pending:!!live, waiting:this.waiting, elapsed:this.elapsed,
      failed:this.failed.size > 0, draft:!!text && !this.final && !this.spans.at(-1)?.sealed,
    });
    return live ?? background;
  }

  async run() {
    if (!this.target || this.controller) return;
    const controller = this.controller = new AbortController();
    const {signal} = controller;
    this.failed.clear();
    try {
      for (let item = this.publish(); item; item = this.publish()) {
        const {end, span} = item;
        let text = span.trim();
        // A growing source can reorder the translation from the very first
        // word. Only offer a guess for a draft, never for a sealed/final span.
        const prior = item.replies.get(this.target);
        const draft = this.useDrafts && !item.sealed && !this.final && prior?.text.length <= 768
          ? prior.text : undefined;
        if (/[\p{L}\p{N}]/u.test(text)) {
          const start = performance.now();
          try {
            text = await this.translate(text, this.target, signal, draft);
          } catch {
            if (signal.aborted) return;
            // A failed history item must not block newer sentences or spin.
            if (end === item.end) this.failed.add(item);
            continue;
          }
          if (signal.aborted) return;
          this.elapsed = performance.now() - start;
        }
        item.replies.set(this.target, {text, end, speculative:!!draft});
      }
    } finally {
      if (!signal.aborted) this.controller = null;
    }
  }
}
