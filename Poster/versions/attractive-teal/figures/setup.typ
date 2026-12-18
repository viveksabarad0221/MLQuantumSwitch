// ============================================================================
//  Setup schematic: heralded photon, folded time-bin interferometer (one BS
//  used on the way out and on the way back), fibre quantum switch with the
//  two Lüders stations, port-resolved readout of the control.
//  Standalone: exported to setup.svg with
//    quarto typst compile figures/setup.typ figures/setup.svg --font-path fonts
//  In the poster: imported as `setup` (native Typst, crisper than the SVG)
// ============================================================================
#import "icons.typ": ink, cblue, cred, grey, pale

#set page(width: auto, height: auto, margin: 0.6cm, fill: none)
#set text(font: "TeX Gyre Heros", size: 24pt, fill: ink)
#show math.equation: set text(font: "Libertinus Math")

#let W = 61.2cm
#let H = 18.4cm

// ---- palette ----------------------------------------------------------------
#let fib = rgb("#1E2A44")        // fibre
#let beam = rgb("#9AA3AF")       // free-space beam
#let elec = rgb("#E69F00")       // electrical trigger
#let hwp-c = rgb("#E8743B")
#let qwp-c = rgb("#5AA6A6")
#let tint = rgb("#F3F4F6")
#let accent = cred
#let ket(x) = $lr(|#x chevron.r)$

// ---- primitives (coordinates are plain numbers in cm) ----------------------
#let pt2(q) = (q.at(0) * 1cm, q.at(1) * 1cm)
#let P(x, y, body) = place(top + left, dx: x * 1cm, dy: y * 1cm, body)
// labels up to 28 pt are enlarged by 20 % so they stay readable on the poster
#let L(x, y, body, size: 24pt, fill: ink, anchor: center + horizon) = place(top + left,
  dx: x * 1cm, dy: y * 1cm, place(anchor, text(size: if size <= 28pt { size * 1.2 } else { size }, fill: fill, body)))

// polyline with rounded corners
#let path(..pts, paint: fib, thickness: 4.5pt, dash: none, r: 0.7) = {
  let p = pts.pos()
  let segs = (curve.move(pt2(p.at(0))),)
  for k in range(1, p.len() - 1) {
    let (a, b, n) = (p.at(k - 1), p.at(k), p.at(k + 1))
    let d1 = calc.sqrt(calc.pow(b.at(0) - a.at(0), 2) + calc.pow(b.at(1) - a.at(1), 2))
    let d2 = calc.sqrt(calc.pow(n.at(0) - b.at(0), 2) + calc.pow(n.at(1) - b.at(1), 2))
    let rr = calc.min(r, d1 / 2, d2 / 2)
    let p1 = (b.at(0) - (b.at(0) - a.at(0)) / d1 * rr, b.at(1) - (b.at(1) - a.at(1)) / d1 * rr)
    let p2 = (b.at(0) + (n.at(0) - b.at(0)) / d2 * rr, b.at(1) + (n.at(1) - b.at(1)) / d2 * rr)
    segs.push(curve.line(pt2(p1)))
    segs.push(curve.quad(pt2(b), pt2(p2)))
  }
  segs.push(curve.line(pt2(p.last())))
  place(top + left, curve(stroke: (paint: paint, thickness: thickness, dash: dash,
    cap: "round", join: "round"), ..segs))
}

// filled triangle pointing in direction dir at (x, y)
#let tri(x, y, dir, color: fib, s: 0.5) = {
  let h = s / 2
  let pts = if dir == "r" { ((x - h, y - h), (x + h, y), (x - h, y + h)) }
    else if dir == "l" { ((x + h, y - h), (x - h, y), (x + h, y + h)) }
    else if dir == "u" { ((x - h, y + h), (x, y - h), (x + h, y + h)) }
    else { ((x - h, y - h), (x, y + h), (x + h, y - h)) }
  place(top + left, polygon(fill: color, ..pts.map(pt2)))
}

// ---- components ---------------------------------------------------------------
#let spool(cx, cy, r: 1.3) = {
  P(cx - r, cy - r, circle(radius: r * 1cm, fill: rgb("#C9D3E0"), stroke: 2pt + ink))
  for f in (0.72, 0.46) {
    P(cx - r * f, cy - r * f, circle(radius: r * f * 1cm, stroke: 1.2pt + ink.lighten(30%)))
  }
  P(cx - 0.18, cy - 0.18, circle(radius: 0.18cm, fill: ink))
}

#let circulator(cx, cy, r: 0.85, ccw: false) = {
  P(cx - r, cy - r, circle(radius: r * 1cm, fill: white, stroke: 2.5pt + ink))
  let a = 0.48
  let n = 24
  let pts = range(n + 1).map(k => {
    let phi = if ccw { -20deg + 260deg * k / n } else { 200deg - 260deg * k / n }
    (cx + a * calc.cos(phi), cy - a * calc.sin(phi))
  })
  place(top + left, curve(stroke: 2pt + ink, curve.move(pt2(pts.at(0))),
    ..pts.slice(1).map(q => curve.line(pt2(q)))))
  tri(pts.last().at(0), pts.last().at(1) + 0.05, "d", color: ink, s: 0.3)
}

// beam-splitter cube; "/" diagonal: a beam moving right is reflected upwards
#let cube(cx, cy, s: 2.0, dashed: false, polarizing: false) = {
  let st = if dashed { (paint: ink, thickness: 2pt, dash: "dashed") } else { 2pt + ink }
  P(cx - s / 2, cy - s / 2, rect(width: s * 1cm, height: s * 1cm,
    fill: if polarizing { rgb("#DCE3EE") } else { pale }, stroke: st))
  path((cx - s / 2, cy + s / 2), (cx + s / 2, cy - s / 2), paint: ink, thickness: 2pt)
}

#let plate(cx, cy, color, h: 1.9) = P(cx - 0.17, cy - h / 2,
  rect(width: 0.34cm, height: h * 1cm, radius: 0.12cm, fill: color, stroke: 1.2pt + ink))

#let coupler(cx, cy, dir) = {
  let pts = if dir == "r" { ((cx - 0.3, cy - 0.45), (cx + 0.3, cy - 0.2), (cx + 0.3, cy + 0.2), (cx - 0.3, cy + 0.45)) }
    else { ((cx + 0.3, cy - 0.45), (cx - 0.3, cy - 0.2), (cx - 0.3, cy + 0.2), (cx + 0.3, cy + 0.45)) }
  place(top + left, polygon(fill: rgb("#555555"), ..pts.map(pt2)))
}

#let ufor(cx, cy, s: 2.4) = {
  // 2x2 switch: bar (thin grey) and cross (ink) connections between the four ports
  let (w, h) = (s, s)
  let (x0, x1) = (cx - w / 2, cx + w / 2)
  let (y0, y1) = (cy - s / 4, cy + s / 4)
  P(x0, cy - h / 2, rect(width: w * 1cm, height: h * 1cm, radius: 0.08cm,
    fill: white, stroke: 2pt + ink))
  for y in (y0, y1) { path((x0, y), (x1, y), paint: grey, thickness: 1.2pt) }
  path((x0, y0), (x1, y1), paint: ink, thickness: 1.6pt)
  path((x0, y1), (x1, y0), paint: ink, thickness: 1.6pt)
}

// detector, fibre arrives from the top
#let detector(cx, ytop, color) = P(cx - 0.65, ytop,
  rect(width: 1.3cm, height: 1.0cm, radius: (bottom: 0.65cm), fill: color, stroke: none))

#let brand = rgb("#0E7C7B")
#let tag(x, y, letter) = L(x, y, circle(radius: 0.75cm, fill: brand, stroke: none,
  align(center + horizon, text(font: "TeX Gyre Heros", weight: "bold", size: 32pt, fill: white, letter))))
#let muted = rgb("#555555")

// Lüders station: couplers, waveplates bracketing a calcite crystal
#let calcite(cx, cy, w: 2.0, h: 1.3) = P(cx - w / 2, cy - h / 2,
  rect(width: w * 1cm, height: h * 1cm, fill: rgb("#E3E9F2"), stroke: 2pt + ink))
#let station(x0, x1, y) = {
  P(x0, y - 1.2, rect(width: (x1 - x0) * 1cm, height: 2.4cm, radius: 0.4cm, fill: tint, stroke: none))
  path((x0 + 0.5, y), (x1 - 0.5, y), paint: beam, thickness: 2pt)
  coupler(x0 + 0.5, y, "r")
  coupler(x1 - 0.5, y, "l")
  plate(x0 + 1.5, y, qwp-c, h: 1.6)
  plate(x0 + 2.2, y, hwp-c, h: 1.6)
  calcite((x0 + x1) / 2, y)
  plate(x1 - 2.2, y, hwp-c, h: 1.6)
  plate(x1 - 1.5, y, qwp-c, h: 1.6)
}

// region title above a shaded box, left-aligned at x
#let title(x, y, body) = L(x, y, text(weight: "bold", body), size: 34pt, anchor: left + horizon)

#let canvas = box(width: W, height: H, {
  // ---- geometry --------------------------------------------------------------
  let yc = 9.6                       // main optical axis
  let (yu, yd) = (yc - 0.6, yc + 0.6) // upper / lower ports of the 2x2 routers
  let (yt1, yt2) = (0.75, 1.9)       // title rows above the shaded boxes
  let ybox = 2.5                     // top of the shaded boxes
  let ydet = 13.4                    // top of the detectors
  let ybus = 17.4                    // trigger bus
  let (nx, ny) = (18.0, yc)          // beam splitter
  let yl = 3.9                       // long arm
  let ux = 30.2                      // interferometer UFOR
  let uy = 6.6                       // ... raised between the long arm and the axis
  let (uu, ud) = (uy - 0.6, uy + 0.6) // its upper / lower ports
  let ytr = 11.55                    // its trigger, along the bottom of the green box
  let xtr = 19.3                     // the bus rises here, before the legend ...
  let xtr2 = 40.7                    // ... and comes back down beside the switch box
  let ysrc = 5.7                     // SPDC source, raised into the free top-left corner
  let yh = 10.4                      // herald detector (top)
  let (s2, s1) = (44.3, 57.4)        // switch UFORs: s1 = entry, s2 = exit
  let (ra, rb) = (46.8, 54.8)        // verticals of the two paths between them
  let rm = (ra + rb) / 2
  let (ya, yb) = (yc - 3.6, yc + 3.6) // stations A and B
  let xo = 59.9                      // outer right vertical (entry and feedback)
  let xf = 42.2                      // outer left vertical (feedback)
  let ye = 3.4                       // entry fibre (through target preparation)
  let yf = yb + 2.9                  // feedback fibre, underneath
  let x-pink = 41.6

  // ---- shaded regions and their titles (outside, on top) ------------------------
  P(15.6, ybox, rect(width: 16.4cm, height: (yc + 1.6 - ybox) * 1cm, radius: 0.6cm, fill: rgb("#EEF4E6"), stroke: none))
  P(x-pink, ybox, rect(width: 19.3cm, height: (yf + 0.7 - ybox) * 1cm, radius: 0.6cm, fill: rgb("#FBEDEC"), stroke: none))
  tag(16.6, ybox + 0.95, [a])
  title(15.6, yt1, [Time-bin interferometer])
  title(x-pink, yt1, [Quantum switch])
  L(x-pink + 0.1, yt2, text(fill: cblue, $ket(e): cal(A) "then" cal(B)$), size: 30pt, anchor: left + horizon)
  L(x-pink + 9.6, yt2, text(fill: cred, $ket(l): cal(B) "then" cal(A)$), size: 30pt, anchor: left + horizon)
  L(36.1, yt1, [Target preparation], size: 26pt)
  L(36.1, yt2 - 0.2, text(fill: rgb("#6E6E6E"))[(characterization only)], size: 22pt)

  // ---- trigger electronics (drawn first, under everything) ---------------------
  path((3.5, yh + 1.0), (3.5, ybus), (6.0, ybus), paint: elec, thickness: 2.5pt, dash: "dashed")
  path((10.4, ybus), (xtr, ybus), (xtr, ytr), (xtr2, ytr), (xtr2, ybus), (s1, ybus),
    paint: elec, thickness: 2.5pt, dash: "dashed")
  for x in (s2, s1) {
    path((x, ybus), (x, yc + 1.25), paint: elec, thickness: 2.5pt, dash: "dashed")
    tri(x, yc + 1.6, "u", color: elec, s: 0.5)
  }
  path((ux, ytr), (ux, uy + 1.25), paint: elec, thickness: 2.5pt, dash: "dashed")
  tri(ux, uy + 1.6, "u", color: elec, s: 0.5)
  P(6.0, ybus - 0.9, rect(width: 4.4cm, height: 1.8cm, radius: 0.3cm, fill: tint, stroke: 2pt + ink))
  path((6.8, ybus + 0.4), (7.6, ybus + 0.4), (7.6, ybus - 0.4), (8.8, ybus - 0.4), (8.8, ybus + 0.4),
    (9.6, ybus + 0.4), paint: accent, thickness: 2.5pt, r: 0.01)
  L(8.2, ybus - 1.55, [Signal generator], size: 26pt, fill: muted)

  // ---- source and herald ---------------------------------------------------------
  P(0.5, ysrc - 2.5, rect(width: 6.0cm, height: 5.0cm, radius: 0.6cm, fill: pale, stroke: 2.5pt + ink,
    align(center + horizon, stack(spacing: 0.5cm,
      text(weight: "bold", size: 30pt)[Type-0],
      text(weight: "bold", size: 30pt)[SPDC],
      text(size: 34pt, $ket(phi^+)$)))))
  path((3.5, ysrc + 2.5), (3.5, yh))
  detector(3.5, yh, grey)
  L(4.4, yh + 0.5, [Herald], size: 26pt, anchor: left + horizon)

  // ---- photon 2: input delay, circulator --------------------------------------------
  // input delay on the source's level, then down to the circulator on the main axis
  path((6.5, ysrc), (11.9, ysrc), (11.9, yc), (13.5 - 0.85, yc))
  spool(9.2, ysrc)
  L(10.2, ysrc - 1.9, [Input delay], size: 26pt)
  path((13.5 + 0.85, yc), (nx - 1.0, yc))
  tri(15.9, yc, "r", s: 0.6)
  circulator(13.5, yc)

  // ---- folded time-bin interferometer -------------------------------------------------
  path((nx + 1.0, yc), (27.6, yc), (27.6, ud), (ux - 1.2, ud))   // short arm
  path((nx, yc - 1.0), (nx, yl), (28.4, yl), (28.4, uu), (ux - 1.2, uu))   // long arm
  spool(23.0, yl, r: 1.2)
  cube(nx, ny)
  L(nx - 1.2, ny + 1.5, [BS], size: 28pt, anchor: right + horizon)
  ufor(ux, uy)
  L(ux, uy - 2.0, [UFOR], size: 26pt)
  // way out and way back: a pair of arrows beside each arm, coloured by time bin
  // (each bin returns through the other arm)
  let side(x1, y1, x2, y2, dir, c) = {
    path((x1, y1), (x2, y2), paint: c, thickness: 4pt)
    tri(x2, y2, dir, color: c, s: 0.7)
  }
  let d = 0.7
  // short arm: |e> out above, |l> back below
  side(20.4, yc - d, 23.6, yc - d, "r", cblue)
  L(24.2, yc - d, $ket(e)$, size: 32pt, fill: cblue, anchor: left + horizon)
  side(23.6, yc + d, 20.4, yc + d, "l", cred)
  L(24.2, yc + d, $ket(l)$, size: 32pt, fill: cred, anchor: left + horizon)
  // long arm: |l> out on the left, |e> back on the right
  side(nx - d, 8.0, nx - d, 5.2, "u", cred)
  L(nx - d - 0.45, 6.6, $ket(l)$, size: 32pt, fill: cred, anchor: right + horizon)
  side(nx + d, 5.2, nx + d, 8.0, "d", cblue)
  L(nx + d + 0.45, 6.6, $ket(e)$, size: 32pt, fill: cblue, anchor: left + horizon)

  // ---- readout: the same BS, port resolved -------------------------------------------
  path((13.5, yc + 0.85), (13.5, ydet))
  path((nx, ny + 1.0), (nx, ydet))
  detector(13.5, ydet, grey)
  detector(nx, ydet, cred)
  L(13.5, ydet + 1.9, $ket(+)$, size: 32pt)
  L(nx, ydet + 1.9, $ket(-)$, size: 32pt, fill: cred)
  tag(11.0, ydet + 0.5, [c])

  // ---- entry: target preparation, straight on into the switch ------------------------------
  path((ux + 1.2, uu), (32.2, uu), (32.2, ye), (33.6, ye))
  path((38.6, ye), (xo, ye), (xo, yu), (s1 + 1.2, yu))
  P(33.0, ye - 1.0, rect(width: 6.2cm, height: 2.0cm, radius: 0.4cm,
    stroke: (paint: rgb("#6E6E6E"), thickness: 2pt, dash: "dashed")))
  path((34.1, ye), (38.1, ye), paint: beam, thickness: 2pt)
  coupler(34.0, ye, "r")
  coupler(38.2, ye, "l")
  cube(36.1, ye, s: 1.4, polarizing: true)
  tri(40.0, ye, "r", s: 0.6)

  // ---- exit: exit UFOR, circulator, back into the interferometer UFOR ----------------------------
  let cbx = 37.2
  path((s2 - 1.2, yu), (cbx + 0.85, yu))
  path((cbx - 0.85, yu), (33.4, yu), (33.4, ud), (ux + 1.2, ud))
  path((cbx, yu + 0.85), (cbx, yu + 1.9))
  circulator(cbx, yu, ccw: true)
  tri(40.6, yu, "l", s: 0.6)

  // ---- quantum switch: entry UFOR -> A or B -> exit UFOR, feedback loop back to entry ------------
  path((s1 - 1.2, yu), (rb, yu), (rb, ya), (ra, ya), (ra, yu), (s2 + 1.2, yu))
  path((s1 - 1.2, yd), (rb, yd), (rb, yb), (ra, yb), (ra, yd), (s2 + 1.2, yd))
  path((s2 - 1.2, yd), (xf, yd), (xf, yf), (xo, yf), (xo, yd), (s1 + 1.2, yd))
  station(ra + 0.3, rb - 0.3, ya)
  station(ra + 0.3, rb - 0.3, yb)
  // station labels on the outer side
  L(rm, ya - 1.85, [#text(size: 38pt, $cal(A)$)#h(0.5em)#text(fill: muted)[#text(size: 28pt, $Delta tau_A = 10.4 "ps"$)]], size: 26pt)
  L(rm, yb + 1.85, [#text(size: 38pt, $cal(B)$)#h(0.5em)#text(fill: muted)[#text(size: 28pt, $Delta tau_B = 18.2 "ps"$)]], size: 26pt)
  tag(43.9, ya - 0.7, [b])
  ufor(s1, yc)
  ufor(s2, yc)
  L(s1, yc - 2.0, [UFOR], size: 26pt)
  L(s2, yc - 2.0, [UFOR], size: 26pt)

  // ---- legend ----------------------------------------------------------------------------
  // (in the free strip under the interferometer, between the |-> detector and the switch box)
  let row(x, i, sym, name) = {
    let y = 12.75 + i * 1.3
    sym(x + 0.6, y)
    L(x + 1.6, y, name, size: 22pt, anchor: left + horizon)
  }
  let (lx1, lx2) = (21.7, 29.1)
  row(lx1, 0, (x, y) => path((x - 0.5, y), (x + 0.5, y)), [Fiber])
  row(lx1, 1, (x, y) => path((x - 0.5, y), (x + 0.5, y), paint: beam, thickness: 2pt), [Free space])
  row(lx1, 2, (x, y) => path((x - 0.5, y), (x + 0.5, y), paint: elec, thickness: 2.5pt, dash: "dashed"), [Trigger])
  row(lx1, 3, (x, y) => detector(x, y - 0.45, grey), [SNSPD])
  row(lx2, 0, (x, y) => plate(x, y, hwp-c, h: 1.0), [HWP])
  row(lx2, 1, (x, y) => plate(x, y, qwp-c, h: 1.0), [QWP])
  row(lx2, 2, (x, y) => calcite(x, y, w: 1.1, h: 0.8), [Calcite])
  row(lx2, 3, (x, y) => ufor(x, y, s: 1.0), [Ultrafast optical router])
})

// for the poster: own fonts, scaled to the width of the column it sits in
#let setup = layout(size => scale(size.width / W * 100%, reflow: true, {
  set text(font: "TeX Gyre Heros", size: 24pt, fill: ink)
  show math.equation: set text(font: "Libertinus Math")
  canvas
}))

// standalone (SVG export)
#canvas
