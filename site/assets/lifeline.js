// Life on a logarithmic time axis: x = 1 - log(T - t) / log(T - t0), T = 2029.
// Recent years carry most of the events, so the log scale spreads them out.
(function () {
  const svg = document.getElementById("lifeline");
  if (!svg) return;
  const NS = "http://www.w3.org/2000/svg", T = 2029, T0 = 2004.0, NOW = 2026.87;
  // [time, label (null = minor, unlabelled), future?, detail shown on hover, label priority]
  const EV = [
    [2004.55, "born, Phuket", false, "Born in Phuket, Thailand; raised in Punjab, India", 1],
    [2010.5, "first laptop", false, "First laptop at 6. Broke it, then fixed it before anyone noticed", 6],
    [2015.5, null, false, "Java at 11, self-taught; rooted friends' phones and sold GTA cheat sheets"],
    [2016.5, "Amazon store", false, "Sold bed sheets and curtains with my mother on Amazon and locally", 7],
    [2017.4, null, false, "School band: rejected at selection, got in anyway, ended up leading the trumpet section"],
    [2018.5, null, false, "Silverzone Computer Olympiad, state rank 2"],
    [2020.6, "online stores", false, "E-commerce stores at 16, including Vaspuche, a fragrance store with 10,000+ perfumes and first orders from South Africa and Australia", 4, "end"],
    [2021.6, "LPU", false, "Skipped 11th and 12th to start a CSE diploma at Lovely Professional University", 5, "start"],
    [2023.75, "Pink Parcel", false, "Period kits to university hostels within seven minutes, 300+ orders", 3],
    [2025.0, "FemoraAI", false, "Women's health app, 4,600+ users", 2],
    [2026.5, "Luna", false, "AI executive assistant for founders", 2],
    [2027.45, "B.Tech", true, "B.Tech, Computer Science, expected June 2027", 8],
  ];
  const el = (n, a, t) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); if (t != null) e.textContent = t; svg.append(e); return e; };
  function draw() {
    svg.innerHTML = "";
    const W = svg.clientWidth, H = svg.clientHeight, L = 4, R = 4, Y = Math.round(H * 0.52);
    const X = t => L + (1 - Math.log(T - t) / Math.log(T - T0)) * (W - L - R);
    el("line", { x1: L, x2: W - R, y1: Y, y2: Y, stroke: "#1D1E20", "stroke-width": 1 });
    for (let yr = 2004; yr <= 2028; yr++) {
      const major = [2004, 2010, 2015, 2020, 2025, 2027].includes(yr);
      el("line", { x1: X(yr), x2: X(yr), y1: Y, y2: Y + (major ? 7 : 4), stroke: major ? "#5B5E63" : "#C9C5BC", "stroke-width": 1 });
      if (major && W > 560) el("text", { x: X(yr), y: Y + 19, "text-anchor": yr === 2004 ? "start" : "middle", "font-size": 10, fill: "#8A8C8F", "font-family": "Geist Mono" }, yr);
    }
    const xn = X(NOW);
    el("line", { x1: xn, x2: xn, y1: 4, y2: Y + 9, stroke: "#6F64A8", "stroke-width": 1, "stroke-dasharray": "2 3" });
    el("text", { x: xn + 5, y: 11, "font-size": 10, fill: "#6F64A8", "font-family": "Geist Mono" }, "now");
    // one row of labels, placed by priority; a label that would collide is dropped (its dot keeps the hover detail)
    const placed = [], title = (n, d) => { const e = document.createElementNS(NS, "title"); e.textContent = d; n.append(e); };
    EV.forEach(([t, label, future, detail]) => {
      const x = X(t), minor = !label;
      title(el("circle", { cx: x, cy: Y, r: minor ? 2.2 : 3.6, fill: minor ? "#A9A6A0" : future ? "#F6F4EF" : "#1D1E20", stroke: minor ? "none" : "#1D1E20", "stroke-width": 1.2 }), detail);
    });
    EV.filter(e => e[1]).sort((p, q) => p[4] - q[4]).forEach(([t, label, , detail, , anchor]) => {
      const x = X(t) + (anchor === "end" ? 2 : anchor === "start" ? -2 : 0);
      const txt = el("text", { x, y: Y - 10, "text-anchor": anchor || (t < 2006 ? "start" : "middle"), "font-size": 10.5, fill: "#1D1E20", "font-family": "Geist" }, label);
      let b = txt.getBBox();
      const shift = Math.max(0, L - b.x) - Math.max(0, b.x + b.width - (W - R));   // keep inside the frame
      if (shift) { txt.setAttribute("x", x + shift); b = txt.getBBox(); }
      const a = b.x - 6, z = b.x + b.width + 6;
      if (!placed.every(([p, q]) => z < p || a > q)) { txt.remove(); return; }
      placed.push([a, z]); title(txt, detail);
    });
    el("text", { x: W - R, y: H - 2, "text-anchor": "end", "font-size": 9.5, fill: "#8A8C8F", "font-family": "Geist Mono" }, "log time · x ∝ −log(2029 − t)");
  }
  draw();
  let tm; addEventListener("resize", () => { clearTimeout(tm); tm = setTimeout(draw, 120); });
})();
