// ============================================================================
//  Pictograms for the "Photonic implementation" table (theory <-> realisation)
//  Used from poster.qmd via  ::: {.col icon="name"}  inside a .pair
// ============================================================================

#let ink = rgb("#111111")
#let cblue = rgb("#1F4A8A")
#let cred = rgb("#D22B26")
#let grey = rgb("#8A8A8A")
#let pale = rgb("#E9EDF3")
#let lw = 2.5pt

#let icon-w = 12cm
#let icon-h = 4.4cm

// --- primitives -------------------------------------------------------------
#let at(x, y, body) = place(top + left, dx: x, dy: y, body)
#let seg(x1, y1, x2, y2, stroke: lw + ink) = place(top + left,
  line(start: (x1, y1), end: (x2, y2), stroke: stroke))
#let lbl(x, y, body, size: 24pt, fill: ink, anchor: center + horizon) = place(top + left, dx: x, dy: y,
  place(anchor, text(size: size, fill: fill, body)))
#let arrowhead(x, y, color: ink, dir: "r", s: 0.45cm) = {
  let pts = if dir == "r" { ((x, y - s / 2), (x + s, y), (x, y + s / 2)) }
    else if dir == "d" { ((x - s / 2, y), (x, y + s), (x + s / 2, y)) }
    else { ((x, y - s / 2), (x - s, y), (x, y + s / 2)) }
  place(top + left, polygon(fill: color, ..pts))
}
#let arrow(x1, y, x2, color: ink, s: 0.45cm) = {
  seg(x1, y, x2 - s, y, stroke: lw + color)
  arrowhead(x2 - s, y, color: color, s: s)
}
// Gaussian pulse sitting on a baseline y0, centred at cx
#let pulse(cx, y0, height, sigma, color, n: 60, thickness: 3pt) = {
  let pts = range(n + 1).map(i => {
    let u = -3.2 + 6.4 * i / n
    (cx + u * sigma, y0 - height * calc.exp(-u * u / 2))
  })
  place(top + left, curve(stroke: (paint: color, thickness: thickness, join: "round"),
    curve.move(pts.at(0)), ..pts.slice(1).map(p => curve.line(p))))
}
#let canvas(w: icon-w, h: icon-h, body) = box(width: w, height: h, body)

// --- theory side -------------------------------------------------------------
#let icon-switch = canvas({
  lbl(0.6cm, 1.0cm, $|+ chevron.r$)
  lbl(0.6cm, 3.2cm, $rho$)
  seg(1.5cm, 1.0cm, 9.2cm, 1.0cm)
  seg(1.5cm, 3.2cm, 11.8cm, 3.2cm)
  at(3.8cm, 0.3cm, rect(width: 4.6cm, height: 3.6cm, fill: white,
    stroke: (paint: ink, thickness: lw, dash: "dashed"),
    align(center + horizon, text(size: 28pt, $cal(A) arrows.lr cal(B)$))))
  at(9.2cm, 0.35cm, rect(width: 2.8cm, height: 1.3cm, stroke: lw + ink, fill: white,
    align(center + horizon, text(size: 22pt, $lr(|-chevron.r) chevron.l - |$))))
})

// --- photonic side -------------------------------------------------------------
#let icon-timebins = canvas({
  arrow(0.4cm, 3.6cm, 12cm)
  lbl(11.6cm, 4.15cm, $t$)
  pulse(3cm, 3.6cm, 2.6cm, 0.4cm, cblue)
  pulse(9cm, 3.6cm, 2.6cm, 0.4cm, cred)
  lbl(3cm, 0.45cm, $e$, fill: cblue)
  lbl(9cm, 0.45cm, $l$, fill: cred)
  seg(4.1cm, 2.3cm, 7.9cm, 2.3cm, stroke: 2pt + grey)
  arrowhead(7.9cm, 2.3cm, color: grey, s: 0.35cm)
  arrowhead(4.1cm, 2.3cm, color: grey, dir: "l", s: 0.35cm)
  lbl(6cm, 1.6cm, [150 ns], size: 22pt, fill: grey)
})

#let icon-walkoff = canvas({
  let y = 2.7cm
  seg(0.3cm, y, 11.9cm, y, stroke: 1.5pt + grey)
  pulse(1.4cm, y, 1.8cm, 0.3cm, ink)
  at(3.0cm, y - 1.2cm, rect(width: 0.25cm, height: 2.4cm, fill: grey, stroke: none))
  at(3.55cm, y - 1.2cm, rect(width: 0.25cm, height: 2.4cm, fill: grey, stroke: none))
  lbl(3.4cm, 0.65cm, [QWP HWP], size: 20pt, fill: grey)
  at(4.6cm, y - 1.1cm, rect(width: 3.5cm, height: 2.2cm, fill: pale, stroke: 2pt + ink))
  lbl(6.35cm, y, [calcite], size: 22pt)
  pulse(9.3cm, y, 1.5cm, 0.25cm, cblue)
  pulse(11.1cm, y, 1.5cm, 0.25cm, cred)
  lbl(9.3cm, 0.65cm, $H$, size: 22pt, fill: cblue)
  lbl(11.1cm, 0.65cm, $V$, size: 22pt, fill: cred)
  seg(9.3cm, 3.4cm, 11.1cm, 3.4cm, stroke: 2pt + grey)
  lbl(10.2cm, 3.95cm, $Delta tau$, size: 22pt, fill: grey)
})

#let icon-npbs = canvas({
  let y = 2.7cm
  // input and active switch
  seg(0.2cm, y, 0.6cm, y)
  at(0.6cm, y - 0.6cm, rect(width: 2.8cm, height: 1.2cm, stroke: lw + ink, fill: white,
    align(center + horizon, text(size: 20pt)[switch])))
  // short path
  seg(3.4cm, y, 7.9cm, y)
  // long path with 150 ns delay
  seg(2.0cm, y - 0.6cm, 2.0cm, 0.7cm)
  seg(2.0cm, 0.7cm, 8.6cm, 0.7cm)
  at(3.9cm, 0.15cm, rect(width: 3.0cm, height: 1.1cm, stroke: lw + ink, fill: white,
    align(center + horizon, text(size: 20pt)[150 ns])))
  seg(8.6cm, 0.7cm, 8.6cm, y - 0.7cm)
  // NPBS
  at(7.9cm, y - 0.7cm, rect(width: 1.4cm, height: 1.4cm, stroke: lw + ink, fill: white))
  seg(7.9cm, y + 0.7cm, 9.3cm, y - 0.7cm, stroke: 2pt + ink)
  // outputs and detectors
  seg(9.3cm, y, 10.9cm, y)
  at(10.9cm, y - 0.5cm, rect(width: 0.75cm, height: 1.0cm, radius: (right: 0.5cm), fill: grey))
  lbl(11.3cm, y - 1.0cm, $c$, size: 22pt, fill: grey)
  seg(8.6cm, y + 0.7cm, 8.6cm, 3.75cm)
  at(8.1cm, 3.75cm, rect(width: 1.0cm, height: 0.6cm, radius: (bottom: 0.45cm), fill: cred))
  lbl(9.4cm, 4.05cm, $d$, size: 22pt, fill: cred, anchor: left + horizon)
})

#let icons = (
  switch: icon-switch,
  timebins: icon-timebins, walkoff: icon-walkoff, npbs: icon-npbs,
)

// a table cell: pictogram and short text side by side (text first on the theory track)
#let icon-scale = 100%
#let iconcell(name, body, text-first: false) = {
  let pic = scale(icon-scale, reflow: true, icons.at(name))
  if text-first {
    grid(columns: (1fr, icon-w * icon-scale), column-gutter: 1cm,
      align: (left + horizon, right + horizon), body, pic)
  } else {
    grid(columns: (icon-w * icon-scale, 1fr), column-gutter: 1cm,
      align: (left + horizon, left + horizon), pic, body)
  }
}
