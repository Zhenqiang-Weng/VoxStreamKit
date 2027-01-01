const dangling = /(?:因为|所以|如果|但是|或者|比如说?|例如|就是说|叫做|需要|一个|一些|比较|跟着)[啊呢呃]?[，,]$/u;
const followingQuestion = /^[，,。]([\p{Script=Han}]{2,12})[？?]/u;
// A confirmed time setting can stand on its own before a long conditional.
const timeSetting = /^(?:(?:就在|早在|在|当|每当|自从|直到)[^，。？！]{2,16}(?:时|之前|之后|期间|时候|以来|[天周月年]前)|(?:就在|早在)?前几(?:天|周|年|个月))[，,]$/u;
const boundary = /^([，,。])([\p{Script=Han}]{2})/u;

// Seal complete sentences once. Only the unfinished suffix changes between confirmations.
// Count Unicode code points so the server's 120-character limit also holds for emoji.
export function nextSpan(text, spoken = false, first = false) {
  let span = "", count = 0, cjk = 0;
  for (const char of text) {
    const previous = span.at(-1);
    span += char;
    count++;
    // Only cross an irreversible speech boundary on confirmed source. Count
    // ideographs separately so a mixed-language term isn't itself a clause.
    if (spoken && /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u.test(char)) cjk++;
    const pause = /[，；;：]/u.test(char) || (char === "," && !/\d/u.test(previous));
    // Keep a dangling connective or verb with its complement when possible.
    const phrase = spoken && pause && (cjk >= (first ? 6 : 10) || count >= (first ? 22 : 38) ||
      (cjk >= 5 && timeSetting.test(span))) &&
      !dangling.test(span);
    if (/[。！？!?\n]/u.test(char) ||
        (char === "." && (!text[span.length] || /\s/u.test(text[span.length]))) ||
        phrase || (spoken && cjk >= 40) ||
        (count >= 48 && /[，,；;、\s]/u.test(char)) || count === 96) {
      return {span, sealed:true};
    }
  }
  return {span, sealed:false};
}

// Keep the displayed source and all its offsets intact. In speech mode avoid
// turning isolated hesitation sounds into a whole utterance in the translation.
function spokenSource(text) {
  const cleaned = text.replace(/(^|[，。！？])[啊嗯呃哎]，/gu, "$1").replace(/[啊嗯呃](?=[，。！？])/gu, "")
    .replace(/^就是说，(?=\p{Script=Han})/u, "");
  return /[\p{L}\p{N}]/u.test(cleaned) ? cleaned : text;
}

async function request(text, target, signal, draft, context, speech_budget) {
  const response = await fetch("./v1/text/translations", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify({text, target_language:target, draft, context, speech_budget}), signal,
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

  get busy() { return !!this.controller || this.historyTimer != null; }

  reset(target = this.target) {
    this.spans = [];
    this.source = "";
    this.target = null;
    return this.switchTarget(target, "", false);
  }

  cancel() {
    this.clearForecast();
    clearTimeout(this.historyTimer);
    this.historyTimer = null;
    this.controller?.abort();
    this.controller = null;
    this.translating = null;
    this.backfilling = false;
    this.onIdle?.();
  }

  setFullSpeech(full) {
    if (this.fullSpeech === full) return;
    this.fullSpeech = full;
    if (!this.spoken || !this.target) return;
    this.cancel();
    // A cached draft can become final without changing its source range
    // (e.g. on a silence endpoint). Refresh it under the new policy.
    for (let i = this.nextCommit; i < this.spans.length; i++) {
      this.spans[i].replies.delete(this.target);
    }
    return this.run();
  }

  switchTarget(target, confirmed = this.source, final = this.final) {
    // The selector can be refreshed while the new translation is in flight.
    // An identical notification must not cancel its pending speech cursor.
    if (this.spoken && target && target === this.target &&
        confirmed === this.source && final === this.final) return;
    let resume;
    if (this.spoken && this.target && target && target !== this.target &&
        confirmed.startsWith(this.source) && this.onLanguageChange) {
      const pending = this.spans[this.nextCommit]?.start ?? this.source.length;
      resume = Math.min(pending, this.onLanguageChange().resume ?? Infinity);
    } else this.onReset?.();
    this.cancel();
    this.historyAfter = performance.now() + 1400;
    this.progress = [];
    this.pace = 0;
    this.target = target;
    this.preview = "";
    this.elapsed = null;
    this.failed.clear();
    this.text = "";
    if (!target) {
      this.render({text:""});
      return;
    }
    this.setSource(confirmed, final);
    // Switching a language re-translates history for display only. An open
    // sentence can still be spoken once it closes in the new language.
    this.nextCommit = this.spans.length - Number(!!this.spans.length && !final && !this.spans.at(-1).sealed);
    if (resume != null) {
      const index = this.spans.findIndex(item => item.start === resume);
      if (index >= 0) this.nextCommit = Math.min(this.nextCommit, index);
    }
    this.contextFrom = this.nextCommit;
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
    if (resume != null) this.liveFrom = Math.min(this.liveFrom, this.nextCommit);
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
      // The separator following an already delivered body belongs to the
      // next source span for coverage. Never speak it as a separate sentence.
      const carry = Number(!!this.spans.at(-1)?.handoff && /[，,。]/u.test(confirmed[start]));
      const part = nextSpan(confirmed.slice(start + carry), this.spoken, start === 0);
      const span = confirmed.slice(start, start + carry) + part.span;
      const end = start + span.length;
      // Enabling speech can split a previously longer open span. Invalidate
      // its draft and detach any outstanding request for the longer text.
      const item = start === tail?.start && end >= tail.end ? tail : {start, replies:new Map()};
      Object.assign(item, {span, end, sealed:part.sealed, carry});
      this.spans.push(item);
      start = end;
    }
    this.source = confirmed;
    this.final = final;
    const last = this.spans.at(-1);
    this.waiting = !!last && !last.sealed && !final && Array.from(last.span.trim()).length < 4;
  }

  // The recognizer can hold punctuation for several seconds after every
  // word of a long clause is stable. Two matching question previews may
  // mark a break, but only confirmed words can cross the playback boundary.
  sealBeforeQuestion(previous) {
    const item = this.spans.at(-1);
    if (!this.spoken || !this.useDrafts || this.final || !item || item.sealed ||
        this.nextCommit !== this.spans.length - 1 || item.carry ||
        dangling.test(item.span + "，")) return false;
    // A long sentence may already have been split at a confirmed comma.
    // Use the same ten-character minimum as a normal spoken clause for its
    // closing part, never for a standalone fragment or after a full stop.
    const leader = this.spans.at(-2);
    const continuation = leader?.sealed && /[，,]$/u.test(leader.span) &&
      leader.span.length + item.span.length >= 20 &&
      (item.span.match(/\p{Script=Han}/gu)?.length ?? 0) >= 10;
    if (item.span.length < 16 && !continuation) return false;
    const question = followingQuestion.exec(this.preview)?.[1];
    if (!question || !previous.startsWith(this.source) ||
        followingQuestion.exec(previous.slice(item.end))?.[1] !== question ||
        !/[几哪谁何怎吗呢么嘛吧]|多久|多少|能否|是否|是不是|有没有|能不能/u.test(question)) return false;
    if (this.backfilling || this.translating === item) this.cancel();
    // Supply only a local prosodic boundary to MT. Preserve the actual
    // confirmed end offset for playback, accounting and subsequent updates.
    const predicted = this.forecast?.span;
    // For Japanese, translate a released thought as a complete sentence.
    // A comma in a compact prompt can drop the subject of the clause.
    item.handoff = this.target !== "ja" && predicted === item.span + "，" ? "，" : "。";
    item.sealed = true;
    item.replies.delete(this.target);
    if (this.forecast?.span === item.span + item.handoff) this.forecast.question = true;
    return true;
  }

  // Preview is boundary evidence only. Never append its words to the
  // irreversible source range. Require the same punctuation AND the same
  // following words twice, even when the confirmed prefix grew in between.
  sealThought(previous) {
    const item = this.spans.at(-1);
    if (!this.spoken || !this.useDrafts || !this.planSpeech || this.final || !item ||
        item.sealed || this.nextCommit !== this.spans.length - 1 ||
        !previous.startsWith(this.source)) return false;
    const match = boundary.exec(this.preview);
    if (!match || !previous.slice(item.end).startsWith(match[0])) return false;
    const body = item.span.slice(item.carry);
    const count = body.match(/\p{Script=Han}/gu)?.length ?? 0;
    // A short closing phrase may finish a long confirmed clause. Only a
    // full stop and an existing left boundary allow this smaller minimum.
    const leader = this.spans.at(-2);
    const closing = match[1] === "。" && leader?.sealed && /[，,]$/u.test(leader.span) &&
      leader.span.length + body.length >= 18;
    if (count < (closing ? 5 : 10) || dangling.test(body + "，") ||
        /(?:的|和|与|以及|在|为|对于|例如|关于|包括|由于|如果|只要|无论|虽然|一旦|不仅|第|百分之|[0-9])$/u.test(body)) return false;
    if (match[1] !== "。" && (count < 12 && !/[了过完]$/u.test(body) ||
        /(?:如果|即使|虽然|只要|一旦|无论|即便)/u.test(body))) return false;
    if (this.backfilling || this.translating === item) this.cancel();
    item.handoff = match[1];
    item.sealed = true;
    item.replies.delete(this.target);
    return true;
  }

  clearForecast(adopt = false) {
    if (!adopt) this.forecast?.controller.abort();
    this.forecast = null;
    this.candidate = null;
  }

  plan(source, end, start, expectQuestion = false) {
    if (!this.spoken || !this.planSpeech) return;
    // The preview may end in a spurious period. Use only a strong boundary
    // or a second confirmed clause as evidence for a closely following turn.
    const after = (this.source + this.preview).slice(end);
    const nextReady = expectQuestion || /[？！?!]/u.test(after) || this.source.length > end &&
      nextSpan(this.source.slice(end), true).sealed;
    return this.planSpeech(source, this.target, nextReady, this.pace, {start, end});
  }

  // A forecast stays private until the final source and context match.
  anticipate(preview, quietMs) {
    const pending = this.forecast;
    const last = this.candidate;
    if (pending) {
      const {item, span} = pending;
      const body = item.span.slice(item.carry);
      const changed = pending.pause && !item.sealed && !this.final && body + preview !== span;
      if (changed || !this.spoken || !(item.sealed || this.final ? span === body + (item.handoff ?? "") : span.startsWith(body))) {
        this.clearForecast();
      } else if (item.sealed || this.final || pending.question) return;
    }
    const item = this.spans.at(-1);
    this.candidate = null;
    if (!this.spoken || !this.useDrafts || this.final || !preview || !item ||
        item.sealed || this.nextCommit !== this.spans.length - 1) return;
    // A comma immediately after a connective can disappear on confirmation.
    // Predict the continuous reading only in this private candidate. The
    // source and the later, exact verification keep every confirmed mark.
    const body = item.span.slice(item.carry);
    const join = dangling.test(body + preview[0]);
    const extended = body + (join ? preview.slice(1) : preview);
    const candidate = nextSpan(extended, true, item.start === 0);
    if (!candidate.sealed) return;
    let {span} = candidate;
    // A short question marks a rapid handoff. ASR may alternate between
    // comma and full stop at the boundary. Only speculate on a previously
    // observed full stop; adoption still requires an exact punctuation match.
    const question = /^[^，,。.!！?？\n]{1,12}[?？]/u.test(extended.slice(span.length));
    const continued = extended.length > span.length && last?.item === item && /[，,]$/u.test(span) &&
      /[。.]$/u.test(last.span) && last.span.slice(0,-1) === span.slice(0,-1);
    if (question && continued) span = last.span;
    // Observe the first match even while some of the body is still a draft.
    // Check the confirmed share only when actually admitting GPU work.
    const following = extended.slice(span.length, span.length + 2);
    const repeats = last?.item === item && last.span === span ? last.repeats + 1 : 1;
    this.candidate = {item, span, following, repeats};
    if (last?.item !== item || (!continued && last.span !== span)) return;
    const suffix = span.slice(body.length);
    const ending = /^(?:\p{P}|[啊嗯呃][，。！？])$/u.test(suffix);
    // Agreement on the first characters *after* a pause helps distinguish
    // a real boundary from the recognizer's tentative terminal punctuation.
    const sameTurn = following.length === 2 && following === last.following && last.span === span;
    const flow = this.pace >= 3 && sameTurn;
    // An unchanged short tail during a pause can be ready long before
    // punctuation commits. Only speculate, never move the speech cursor.
    const steady = this.experimentalScheduling && this.planSpeech && repeats >= 3 && body.length >= 10 &&
      /^\p{Script=Han}{1,3}[，。！？]$/u.test(suffix);
    // While waiting for the silence endpoint, translate one stable short
    // answer. Never prepare audio or advance the speech cursor on this hint.
    const pause = this.experimentalScheduling && this.fullSpeech && quietMs >= 320 &&
      repeats >= 3 && body.length >= 2 && span.length >= 6 && span.length < 18 &&
      span === body + preview && /[。！？.?!]$/u.test(span) && !this.speechBusy?.();
    if (!pause && (Array.from(span).length < (flow ? 10 : ending ? 12 : steady ? 14 : 18) ||
        body.length < (flow ? 6 : sameTurn ? 9 : 10) ||
        suffix.length > body.length + Number(sameTurn))) return;
    // A stable, longer ending can supersede a premature full stop. Compute
    // a compact alternative but require a question before using that budget.
    // A tentative stop often becomes a comma just before the question
    // mark arrives. Avoid preparing a long translation only to abandon it
    // and restart the same clause with a tighter budget one round later.
    const continuing = continued && following.length === 2 && suffix.length <= 4;
    const anticipateQuestion = !question && !!this.planSpeech && span.length >= 20 &&
      ((/[。.]$/u.test(span) && suffix.length > 4) || continuing);
    if (anticipateQuestion && body.length < 0.6 * span.length) return;
    let replacedStop = false;
    if (this.forecast) {
      // A tentative period often turns into a comma and then back. Don't
      // cancel useful work for that one change without a nearby question.
      if (this.experimentalScheduling && continued && !question && !continuing && pending.span === last.span) return;
      if (question && pending.anticipateQuestion && pending.span === span) {
        pending.question = true;
        this.prepareForecast(pending);
        return;
      }
      // Allow one strict extension. A string of tentative stops must not
      // restart the worker on every preview while the speaker is still talking.
      replacedStop = anticipateQuestion && !pending.replacedStop && /[。.]$/u.test(pending.span) &&
        span.length > pending.span.length && span.startsWith(pending.span.slice(0,-1));
      if (!question && !replacedStop && !continued) return;
      this.clearForecast();
      this.candidate = {item, span, following, repeats};
    }
    if (this.backfilling || (question && this.controller && this.translating === item)) {
      this.cancel();
      this.historyAfter = performance.now() + 1200;
    }
    if (this.controller) return;
    const controller = new AbortController();
    const context = this.contextFor(item);
    const source = this.fullSpeech ? span.trim() : spokenSource(span.trim());
    const plan = this.plan(source, item.start + item.carry + span.length, item.start, anticipateQuestion);
    const task = {item, span, controller, context, source, plan, question, anticipateQuestion, pause,
      continuing, replacedStop};
    this.forecast = task;
    this.onForecast?.("start", item.start, item.start + item.carry + span.length);
    task.result = this.translateForecast(task);
  }

  prepareForecast(task) {
    const {text, item, span, plan, controller, question} = task;
    if (task.pause || !text || this.forecast !== task || controller.signal.aborted || item.sealed || this.final) return;
    const suffix = span.slice(item.span.length - item.carry);
    const nearEnd = span.length >= 14 && /^\p{P}$/u.test(suffix);
    if (!question && ((task.anticipateQuestion && !task.continuing) ||
        (!nearEnd && span.length < 20) || suffix.length > 4)) return;
    this.onPrepare?.({text, language:this.target, start:item.start, end:item.start+item.carry+span.length, plan},
      controller.signal, question);
  }

  async translateForecast(task) {
    const {source, context, controller, plan} = task;
    try {
      const text = await this.translate(source, this.target, controller.signal, undefined, context, plan?.budget);
      task.text = text;
      this.prepareForecast(task);
      return text;
    } catch {
      return null; // A normal live request will retry a failed prediction.
    }
  }

  update(confirmed, final = false, preview = "", endpoint = false, quietMs = 0) {
    if (!this.target) return;
    if (!confirmed.startsWith(this.source)) return this.switchTarget(this.target, confirmed, final);
    if (final) {
      // Finish history in the same pass as the last sentence. A deferred
      // live timer must not run a second time after the page reports done.
      clearTimeout(this.historyTimer);
      this.historyTimer = null;
    }
    const changed = confirmed !== this.source || (final && !this.final);
    const previous = this.source + this.preview;
    this.preview = final ? "" : preview;
    if (changed) {
      const now = performance.now();
      this.progress.push({at:now, end:confirmed.length});
      while (this.progress.length > 1 && this.progress[0].at < now - 4500) this.progress.shift();
      const first = this.progress[0];
      const chars = confirmed.slice(first.end).match(/\p{Script=Han}/gu)?.length ?? 0;
      this.pace = now - first.at < 600 ? 0 : Math.min(10, 1000 * chars / (now - first.at));
      this.setSource(confirmed, final);
    }
    // A silence endpoint also releases one-word replies with no punctuation.
    // Do not end the translation session or commit the next speaker's draft.
    const tail = this.spans.at(-1);
    const release = endpoint && !!tail && !tail.sealed;
    if (release) {
      tail.sealed = true;
      this.waiting = false;
    }
    const sealed = release || this.sealBeforeQuestion(previous) || this.sealThought(previous);
    this.anticipate(preview, quietMs);
    if (!changed && !sealed) return;
    if (this.backfilling && (this.spans[this.nextCommit]?.sealed || final)) {
      this.cancel();
      this.historyAfter = performance.now() + 1200;
    }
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
    const speaking = this.spoken && this.useDrafts && !this.final && this.speechBusy?.();
    let live, background, gap = false, text = "", history = 0, latestEnd = 0;
    for (const [index, item] of this.spans.entries()) {
      const reply = item.replies.get(this.target);
      // In spoken mode small extensions of a visible draft can wait. Every
      // sealed span still gets a fresh, complete decode.
      const coalesce = this.spoken && !this.final && !item.sealed && reply &&
        item.end > reply.end && item.end - reply.end < 5;
      const anticipating = this.forecast?.item === item && !item.sealed && !this.final;
      // Don't compete with the voice for a small draft or a minor rewrite.
      // Confirmed clauses, forecasts and the final flush always stay eligible.
      const defer = speaking && !item.sealed && (item.span.length < 12 || (reply && item.end - reply.end < 10));
      const needsTranslation = !anticipating && !defer && (!reply || (!coalesce && reply.end !== item.end) ||
        (reply.speculative && (this.final || item.sealed)));
      if (needsTranslation && !(this.waiting && item === this.spans.at(-1))) {
        if (index < this.liveFrom) {
          history++;
          if (!this.failed.has(item)) background = item;
        } else if (!this.failed.has(item) && (!live || (history && !(this.spoken && live.sealed)))) {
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
    // Preserve source order even if the newest sentence was translated first.
    // A draft can change from its very first word, so never read a partial reply.
    while (this.nextCommit < this.spans.length) {
      const item = this.spans[this.nextCommit];
      if (!item.sealed && !this.final) break;
      const reply = item.replies.get(this.target);
      if (!this.failed.has(item)) {
        if (!reply || reply.end !== item.end || reply.speculative) break;
        if (/[\p{L}\p{N}]/u.test(reply.text)) {
          this.onCommit?.({text:reply.text, language:this.target, start:item.start, end:item.end,
            ...(item.handoff && {handoff:item.handoff}),
            ...(reply.plan && {plan:reply.plan}), ...(reply.preparedEnd && {preparedEnd:reply.preparedEnd})});
        }
      }
      this.nextCommit++;
    }
    this.render({
      text, latestEnd, history, pending:!!live, waiting:this.waiting, elapsed:this.elapsed,
      failed:this.failed.size > 0, draft:!!text && !this.final && !this.spans.at(-1)?.sealed,
    });
    return live ?? (this.forecast && !this.final ? null : background);
  }

  contextFor(item) {
    if (!this.spoken && !this.useContext) return;
    const index = this.spans.indexOf(item);
    if (index <= this.contextFrom) return;
    const previous = this.spans[index - 1];
    const reply = previous.replies.get(this.target);
    if (!previous.sealed || !reply || reply.speculative || reply.end !== previous.end ||
        this.failed.has(previous) || !reply.text || reply.text.length > 384 ||
        /[\r\n]/u.test(reply.text) || !/[\p{L}\p{N}]/u.test(reply.text)) return;
    return {text:reply.source.replace(/[\r\n]+/gu, " "), translation:reply.text};
  }

  async run() {
    if (!this.target || this.controller) return;
    const controller = this.controller = new AbortController();
    const {signal} = controller;
    this.failed.clear();
    try {
      for (let item = this.publish(); item; item = this.publish()) {
        // Yield the shared GPU between history items. Leave the live path
        // unlocked so a new confirmation need not wait for this timer.
        const history = this.spoken && !this.final && item.start < this.spans[this.liveFrom]?.start;
        const delay = this.historyAfter - performance.now();
        if (history && (delay > 0 || this.speechBusy?.())) {
          this.historyTimer ??= setTimeout(() => {
            this.historyTimer = null;
            this.run();
          }, Math.max(delay, 250));
          break;
        }
        const {end, span} = item;
        const phrase = span.slice(item.carry) + (item.handoff ?? "");
        let text = phrase.trim();
        if (this.spoken && !this.fullSpeech) text = spokenSource(text);
        const source = text;
        let plan, preparedEnd;
        // A growing source can reorder the translation from the very first
        // word. Only offer a guess for a draft, never for a sealed/final span.
        const prior = item.replies.get(this.target);
        const draft = this.useDrafts && !item.sealed && !this.final && prior?.text.length <= 768
          ? prior.text : undefined;
        if (/[\p{L}\p{N}]/u.test(text)) {
          const start = performance.now();
          try {
            this.backfilling = history;
            this.translating = item;
            const context = this.contextFor(item);
            const task = this.forecast;
            let prepared;
            const replan = task?.item === item && task.anticipateQuestion && !task.question;
            if (task?.item === item && (item.sealed || this.final)) {
              // If the predicted question never came, the private result is
              // still valid when the actual request would use the same budget.
              if (replan) plan = this.plan(source, end, item.start);
              if ((!replan || (this.experimentalScheduling && task.plan?.budget === plan?.budget)) &&
                  task.span === phrase && task.source === source &&
                  task.context?.text === context?.text && task.context?.translation === context?.translation) {
                prepared = await task.result;
                if (signal.aborted) return;
                if (prepared) {
                  if (!replan) plan = task.plan;
                  if (item.handoff) preparedEnd = item.start + item.carry + task.span.length;
                  this.onForecast?.("hit", item.start, end);
                }
              }
              this.clearForecast(!!prepared);
            }
            if (!prepared && !replan && (item.sealed || this.final) && item.start >= this.spans[this.nextCommit]?.start) {
              plan = this.plan(source, end, item.start);
            }
            text = prepared || await this.translate(text, this.target, signal, draft, context, plan?.budget);
          } catch {
            if (signal.aborted) return;
            // A failed history item must not block newer sentences or spin.
            if (end === item.end) this.failed.add(item);
            continue;
          }
          if (signal.aborted) return;
          this.elapsed = performance.now() - start;
        }
        item.replies.set(this.target, {text, source, end, speculative:!!draft, plan, preparedEnd});
        if (history) this.historyAfter = performance.now() + 1200;
      }
    } finally {
      if (!signal.aborted) {
        this.translating = null;
        this.backfilling = false;
        this.controller = null;
        if (this.final) this.clearForecast();
        if (!this.busy) this.onIdle?.();
      }
    }
  }
}
