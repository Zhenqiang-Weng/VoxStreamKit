function surface(canvas) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const scale = Math.min(devicePixelRatio, 2);
  if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return {ctx, width, height};
}

// Layered line ribbons form a resting illustration, moving with the input envelope.
export function signal(canvas) {
  let running = false, power = 0, target = 0, phase = 0, previous = 0;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  function draw() {
    const {ctx, width: w, height: h} = surface(canvas);
    const compact = w < 560;
    const x0 = Math.max(compact ? 155 : 216, w * .245);
    const span = w - x0;
    const baseline = h * (compact ? .411 : .486);
    const gain = h * (compact ? .69 : 1) * (running ? .58 + .49 * power : .99);
    const halo = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
    halo.addColorStop(0, "rgba(107,76,246,.32)");
    halo.addColorStop(.6, "rgba(86,66,234,.13)");
    halo.addColorStop(1, "rgba(88,75,246,0)");
    ctx.save();
    ctx.translate(x0 + .56 * span, baseline);
    ctx.scale(span * .49, gain * .83);
    ctx.fillStyle = halo;
    ctx.fillRect(-1,-1,2,2);
    ctx.restore();
    ctx.globalCompositeOperation = "lighter";
    const bell = (x, a, b) => Math.exp(-(((x-a)/b)**2));
    const wobble = Math.sin(phase);
    function ribbon(kind, count, colors, opacity) {
      const ink = ctx.createLinearGradient(x0, 0, w, 0);
      ink.addColorStop(0, "transparent");
      for (const [at, color] of colors) ink.addColorStop(at, color);
      ctx.strokeStyle = ink;
      for (let line = 0; line <= count; line++) {
        const t = line / count;
        ctx.beginPath();
        for (let px = 0; px <= span + 3; px += 2.5) {
          const u = px / span;
          const x = u + .015 * wobble * Math.sin(10*u + 2*t) + .014 * Math.sin(phase * 1.4 + 5 * t);
          let wave;
          if (kind === 0) {
            wave = -.115*bell(x,.225+.085*t,.085) + .19*bell(x,.40-.05*t,.107)
              - (.41-.20*t)*bell(x,.515+.145*t,.080+.041*t)
              + (.355-.105*t)*bell(x,.67+.103*t,.098)
              - .135*bell(x,.858+.026*t,.076) + .052*bell(x,.966,.056);
          } else if (kind === 1) {
            wave = .083*bell(x,.22,.068) - .148*bell(x,.36+.055*t,.085)
              + (.31-.17*t)*bell(x,.49+.112*t,.094+.023*t)
              - (.23+.09*t)*bell(x,.69+.134*t,.113)
              + .113*bell(x,.875+.061*t,.077);
          } else {
            wave = (.06+.06*t)*Math.sin(18*x - 1.05 + 4.55*t + .18*phase)
              * bell(x,.6,.385) + .024*Math.sin(27*x+6*t);
          }
          const y = baseline + gain * wave;
          if (!px) ctx.moveTo(x0, y); else ctx.lineTo(x0+px,y);
        }
        ctx.lineWidth = line === 0 ? 1.5 : .89;
        ctx.globalAlpha = line === 0 ? opacity * 2.35 : opacity * (.5 + .5 * Math.cos(2.6*t));
        ctx.stroke();
      }
    }
    ribbon(2, 20, [[.26,"#5137d5"],[.6,"#6446ec"],[1,"#3b70d5"]], .3);
    ribbon(1, 36, [[.2,"#392eaa"],[.47,"#6545ff"],[.74,"#4187ff"],[1,"#4555d2"]], .31);
    ribbon(0, 43, [[.16,"#513ac8"],[.42,"#9464ff"],[.56,"#986aff"],[.74,"#5154ff"],[1,"#3860db"]], .41);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = "source-over";
  }
  function tick(now) {
    if (!running || reduced.matches) return;
    if (now - previous >= 40) {
      power = power * .72 + target * .28;
      target *= .91;
      phase += .062 + power * .098;
      draw();
      previous = now;
    }
    requestAnimationFrame(tick);
  }
  new ResizeObserver(draw).observe(canvas);
  return {
    live(active) {
      if (active === running) return;
      running = active;
      if (active) requestAnimationFrame(tick);
      else { phase = power = target = 0; draw(); }
    },
    meter(rms) { target = Math.min(1, rms * 38); },
  };
}

export function plot(canvas, hint, tooltip) {
  let points = [], hover = null;
  const pad = 34;
  function draw() {
    const {ctx, width: w, height: h} = surface(canvas);
    const top = 9, bottom = h - 10;
    const peak = Math.max(0, ...points.map(p => p.compute));
    const unit = peak <= 100 ? 5 : peak <= 400 ? 25 : 100;
    const max = peak ? Math.max(4 * unit, Math.ceil(peak * 1.12 / (4 * unit)) * 4 * unit) : 200;
    const steps = h < 104 ? 2 : 4;
    ctx.font = '11px -apple-system, "Segoe UI", sans-serif';
    ctx.fillStyle = "#9196aa";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.strokeStyle = "#e5e7f0";
    ctx.lineWidth = 1;
    for (let i=0; i<=steps; i++) {
      const y = Math.round(bottom - (bottom-top) * i / steps) + .5;
      ctx.fillText(String(max * i / steps), 0, y);
      ctx.beginPath(); ctx.setLineDash(i ? [4,4] : []);
      ctx.moveTo(pad, y); ctx.lineTo(w,y); ctx.stroke();
    }
    ctx.setLineDash([]);
    hint.hidden = !!points.length;
    tooltip.hidden = !points.length || hover === null;
    if (!points.length) return;
    const x = i => pad + 3 + i * (w - pad - 8) / Math.max(1, points.length - 1);
    const y = i => bottom - points[i].compute / max * (bottom-top);
    const end = points.length - 1;
    const fill = ctx.createLinearGradient(0,top,0,bottom);
    fill.addColorStop(0,"#7960fc35"); fill.addColorStop(1,"#7960fc05");
    ctx.beginPath();
    points.forEach((_, i) => ctx.lineTo(x(i), y(i)));
    ctx.strokeStyle = "#755cf4"; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.stroke();
    ctx.lineTo(x(end),bottom); ctx.lineTo(x(0),bottom); ctx.fillStyle = fill; ctx.fill();
    const i = hover === null ? end : Math.min(end,Math.max(0,Math.round((hover-x(0))/(x(1)-x(0)))));
    ctx.beginPath(); ctx.arc(x(i),y(i),4,0,2*Math.PI); ctx.fillStyle = "#7155ee"; ctx.fill();
    ctx.strokeStyle = "#fff"; ctx.stroke();
    if (hover !== null) {
      tooltip.textContent = "第 " + points[i].index + " 轮  ·  " + points[i].compute.toFixed(1) + " ms";
      tooltip.style.left = Math.min(Math.max(x(i)-65,0), w-tooltip.offsetWidth) + "px";
    }
  }
  canvas.addEventListener("pointermove", e => { hover = e.offsetX; draw(); });
  canvas.addEventListener("pointerleave", () => { hover = null; draw(); });
  new ResizeObserver(draw).observe(canvas);
  return rounds => { points = rounds.slice(-30); draw(); };
}
