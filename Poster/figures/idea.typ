// ============================================================================
//  Concept figure for row 1: switch circuit + compatible / incompatible contrast
//  Used from poster.qmd via a raw Typst block:  #idea
// ============================================================================
#import "icons.typ": at, seg, lbl, arrowhead, arrow, ink, cblue, cred, grey, pale

#let W = 42cm
// The circuit + equations (top part) is drawn on a wider canvas WT and shrunk by g,
// its fonts enlarged by fs, so its drawing shrinks more than its text (text: g * fs).
// The compatible / incompatible cards below are drawn separately and shrunk by k
// (spheres and text together), still spanning the full width.
#let g = 0.8
#let fs = 1.15
#let WT = W / g
#let HT = 15.2cm
#let k = 0.82
#let gap = 0.6cm
#let HC = 6.6cm
#let H = HT * g + gap + HC * k
#let head(body) = text(font: "TeX Gyre Heros", weight: "bold", size: 30pt, body)
#let ket(x) = $lr(|#x angle.r)$

// a gate box on a lane
#let gate(x, y, body, color) = at(x, y - 1.1cm, rect(width: 3.4cm, height: 2.2cm,
  fill: white, stroke: 2.5pt + color, align(center + horizon, text(size: 36pt * fs, body))))

// shaded Bloch sphere with the eigenbases of A and B (B rotated by `th` from A)
#let bgrey = rgb("#6E6E6E")
#let bloch(cx, cy, r, th) = {
  at(cx - r, cy - r, circle(radius: r, stroke: 2pt + rgb("#9AA3AF"),
    fill: gradient.radial(white, rgb("#C9D3E0"), center: (35%, 30%), radius: 85%)))
  at(cx - r, cy - 0.28 * r, ellipse(width: 2 * r, height: 0.56 * r,
    stroke: (paint: rgb("#9AA3AF"), thickness: 1.5pt, dash: "dashed")))
  let axis(phi, paint, dash: none) = {
    let dx = r * calc.sin(phi)
    let dy = r * calc.cos(phi)
    seg(cx - dx, cy + dy, cx + dx, cy - dy, stroke: (paint: paint, thickness: 4pt, dash: dash))
    for (x, y) in ((cx - dx, cy + dy), (cx + dx, cy - dy)) {
      at(x - 0.24cm, y - 0.24cm, circle(radius: 0.24cm, fill: paint, stroke: 1.5pt + white))
    }
  }
  if th != 0deg { axis(th, bgrey, dash: "dashed") }
  axis(0deg, ink)
  if th == 0deg {
    lbl(cx + 0.35cm, cy - r - 0.55cm, $A, B$, size: 30pt, anchor: left + horizon)
  } else {
    lbl(cx, cy - r - 0.6cm, $A$, size: 30pt)
    lbl(cx + (r + 0.6cm) * calc.sin(th), cy - (r + 0.6cm) * calc.cos(th), $B$, size: 30pt, fill: bgrey)
    let a = 1.2cm
    let n = 24
    let pts = range(n + 1).map(k => {
      let p = th * k / n
      (cx + a * calc.sin(p), cy - a * calc.cos(p))
    })
    place(top + left, curve(stroke: 2pt + ink, curve.move(pts.at(0)),
      ..pts.slice(1).map(p => curve.line(p))))
    lbl(cx + 1.75cm * calc.sin(th / 2), cy - 1.75cm * calc.cos(th / 2), $theta$, size: 26pt)
  }
}

// one compatible / incompatible card
#let case(x, y, w, h, th, title, statement) = {
  at(x, y, rect(width: w, height: h, radius: 0.5cm, fill: rgb("#F3F4F6"), stroke: none))
  let r = 2.3cm
  bloch(x + 1.2cm + r, y + h / 2 + 0.3cm, r, th)
  at(x + 2 * r + 2.6cm, y + h / 2 - 1.5cm, {
    head(title)
    v(0.35cm)
    text(size: 32pt, statement)
  })
}

#let top-part = box(width: WT, height: HT, {
  // ---- circuit -------------------------------------------------------------
  let yc = 0.9cm           // control wire
  let y0 = 4.9cm           // lane |0>: A then B
  let y1 = 9.1cm           // lane |1>: B then A
  let ys = (y0 + y1) / 2   // system in/out
  let ft = 1.7cm           // switch frame top
  let fb = 12.4cm          // switch frame bottom
  lbl(0.9cm, yc, ket($+$), size: 34pt * fs)
  lbl(0.9cm, ys, $rho$, size: 34pt * fs)
  seg(1.9cm, yc, 25cm, yc)
  seg(1.9cm, ys, 4.5cm, ys)
  // switch: dashed frame, control connection
  at(4.5cm, ft, rect(width: 17cm, height: fb - ft,
    stroke: (paint: ink, thickness: 2.5pt, dash: "dashed")))
  seg(12.6cm, yc, 12.6cm, ft, stroke: 2.5pt + ink)
  at(12.35cm, yc - 0.25cm, circle(radius: 0.25cm, fill: ink, stroke: none))
  // the two orders: tinted box around the pair of gates, Kraus operator outside it
  for (y, c) in ((y0, cblue), (y1, cred)) {
    at(7.6cm, y - 1.55cm, rect(width: 10cm, height: 3.1cm, radius: 0.35cm,
      fill: c.lighten(88%), stroke: 2pt + c))
    seg(4.5cm, ys, 6.3cm, y, stroke: 2.5pt + c)
    seg(6.3cm, y, 19.7cm, y, stroke: 2.5pt + c)
    seg(19.7cm, y, 21.5cm, ys, stroke: 2.5pt + c)
  }
  gate(8.4cm, y0, $cal(A)$, cblue)
  gate(13.4cm, y0, $cal(B)$, cblue)
  gate(8.4cm, y1, $cal(B)$, cred)
  gate(13.4cm, y1, $cal(A)$, cred)
  lbl(12.6cm, y0 - 2.3cm, $Q_j P_i$, size: 32pt * fs, fill: cblue)
  lbl(12.6cm, y1 + 2.3cm, $P_i Q_j$, size: 32pt * fs, fill: cred)
  lbl(6.6cm, y0 - 0.75cm, ket($0$), size: 30pt * fs, fill: cblue)
  lbl(6.6cm, y1 + 0.75cm, ket($1$), size: 30pt * fs, fill: cred)
  seg(21.5cm, ys, 22.2cm, ys)
  // projection of the control on |->
  at(25cm, yc - 0.9cm, rect(width: 4.6cm, height: 1.8cm, stroke: 2.5pt + ink, fill: white,
    align(center + horizon, text(size: 32pt * fs, $ket(-) angle.l - |$))))
  arrow(29.6cm, yc, 31.6cm)
  lbl(32.0cm, yc, $p_- = display(1/2) "MED"_rho^2$, size: 34pt * fs, anchor: left + horizon)

  // ---- why |-> : the commutator ---------------------------------------------
  // definition of the outcome, right under p_-
  place(top + right, dy: 2.6cm, text(size: 31pt * fs,
    $display("MED"_rho = sqrt(1 - op("Re") sum_(i j) op("Tr")[rho thin P_i Q_j P_i Q_j]))$))
  // explanation: why the |-> branch carries the commutator
  place(top + right, dy: 6.3cm, rect(radius: 0.5cm, fill: white, inset: (x: 1.0cm, y: 0.8cm),
    stroke: 2pt + rgb("#9AA3AF"), align(left, text(size: 31pt * fs, stack(spacing: 1.3cm,
    $display(1/sqrt(2) sum_(i j) (#text(fill: cblue, $Q_j P_i ket(0)$) + #text(fill: cred, $P_i Q_j ket(1)$)) ket(psi_(i j)))$,
    pad(left: 1.2cm, $display(= 1/2 sum_(i j) ({Q_j, P_i} ket(+) + #box(fill: pale, inset: (x: 0.25em, y: 0.35em), radius: 0.2em, baseline: 0.35em,
      $[Q_j, P_i] ket(-)$)) ket(psi_(i j)))$),
    pad(left: 1.2cm, text(size: 28pt * fs, fill: rgb("#555555"),
      $angle.l psi_(i j) | psi_(i' j') angle.r = delta_(i i') delta_(j j')$)),
  )))))
})

// ---- compatible vs incompatible -------------------------------------------
#let cases-part = {
  let gutter = 1.2cm
  let wc = (W / k - gutter) / 2
  box(width: W / k, height: HC, {
    case(0cm, 0cm, wc, HC, 0deg, [Compatible], $[P_i, Q_j] = 0 ==> p_- = 0$)
    case(wc + gutter, 0cm, wc, HC, 50deg, [Incompatible], $[P_i, Q_j] != 0 ==> p_- > 0$)
  })
}

#let canvas = box(width: W, height: H, {
  place(top + left, scale(g * 100%, origin: top + left, top-part))
  place(top + left, dy: HT * g + gap, scale(k * 100%, origin: top + left, cases-part))
})

// scales to the width of the column it sits in
#let idea = layout(size => scale(size.width / W * 100%, reflow: true, canvas))
