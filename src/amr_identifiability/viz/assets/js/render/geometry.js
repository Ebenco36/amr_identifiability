/* Node shapes and edge geometry.
 *
 * Shapes are lists of path commands (["M",x,y], ["L",x,y], ["C",x1,y1,x2,y2,x,y], ["Z"]) relative
 * to the node centre, so the SVG writer, the PDF writer and the live view draw the same outline.
 * Each role has its own shape, so a role never depends on colour alone:
 *
 *   fully observed        rounded rectangle
 *   partially observed    rounded rectangle with a second, inner outline
 *   missingness indicator hexagon with pointed ends
 *   recorded proxy        stadium (fully rounded ends)
 *   latent                ellipse, dashed outline
 */
(function (MG) {
  "use strict";

  const LABEL_SIZE = 13;
  const HEIGHT = 28;
  const PAD_X = 11;
  const K = 0.5522847498; // cubic Bezier circle constant

  function nodeSize(id, role) {
    const w = Math.max(38, MG.metrics.textWidth(id, LABEL_SIZE) + 2 * PAD_X);
    if (role === "latent") return { w: w + 10, h: HEIGHT + 6 };
    if (role === "missingness indicator") return { w: w + 10, h: HEIGHT };
    return { w, h: HEIGHT };
  }

  function roundedRect(w, h, r) {
    const x = -w / 2, y = -h / 2;
    r = Math.min(r, w / 2, h / 2);
    const c = r * (1 - K);
    return [
      ["M", x + r, y],
      ["L", x + w - r, y],
      ["C", x + w - c, y, x + w, y + c, x + w, y + r],
      ["L", x + w, y + h - r],
      ["C", x + w, y + h - c, x + w - c, y + h, x + w - r, y + h],
      ["L", x + r, y + h],
      ["C", x + c, y + h, x, y + h - c, x, y + h - r],
      ["L", x, y + r],
      ["C", x, y + c, x + c, y, x + r, y],
      ["Z"],
    ];
  }

  function ellipse(rx, ry) {
    const kx = rx * K, ky = ry * K;
    return [
      ["M", rx, 0],
      ["C", rx, ky, kx, ry, 0, ry],
      ["C", -kx, ry, -rx, ky, -rx, 0],
      ["C", -rx, -ky, -kx, -ry, 0, -ry],
      ["C", kx, -ry, rx, -ky, rx, 0],
      ["Z"],
    ];
  }

  function hexagon(w, h) {
    const d = h / 2.6, x = w / 2, y = h / 2;
    return [["M", -x + d, -y], ["L", x - d, -y], ["L", x, 0], ["L", x - d, y], ["L", -x + d, y], ["L", -x, 0], ["Z"]];
  }

  /** Outline commands, plus an optional inner outline for partially observed nodes. */
  function nodeShape(role, w, h) {
    switch (role) {
      case "latent":
        return { outline: ellipse(w / 2, h / 2) };
      case "missingness indicator":
        return { outline: hexagon(w, h) };
      case "recorded proxy":
        return { outline: roundedRect(w, h, h / 2) };
      case "partially observed":
        return { outline: roundedRect(w, h, 7), inner: roundedRect(w - 6, h - 6, 4.5) };
      default:
        return { outline: roundedRect(w, h, 7) };
    }
  }

  /** Flatten an outline into a polygon for ray intersection. */
  function flatten(cmds, steps = 8) {
    const pts = [];
    let cx = 0, cy = 0, sx = 0, sy = 0;
    for (const c of cmds) {
      if (c[0] === "M") {
        cx = sx = c[1];
        cy = sy = c[2];
        pts.push([cx, cy]);
      } else if (c[0] === "L") {
        cx = c[1];
        cy = c[2];
        pts.push([cx, cy]);
      } else if (c[0] === "C") {
        const [, x1, y1, x2, y2, x, y] = c;
        for (let i = 1; i <= steps; i++) {
          const t = i / steps, u = 1 - t;
          pts.push([
            u * u * u * cx + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t * t * t * x,
            u * u * u * cy + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t * y,
          ]);
        }
        cx = x;
        cy = y;
      } else if (c[0] === "Z") {
        cx = sx;
        cy = sy;
      }
    }
    return pts;
  }

  /** Distance from the centre to the outline along direction (dx, dy). */
  function rayDistance(poly, dx, dy) {
    const len = Math.hypot(dx, dy) || 1;
    dx /= len;
    dy /= len;
    let best = Infinity;
    for (let i = 0; i < poly.length; i++) {
      const [ax, ay] = poly[i];
      const [bx, by] = poly[(i + 1) % poly.length];
      const ex = bx - ax, ey = by - ay;
      const den = dx * ey - dy * ex;
      if (Math.abs(den) < 1e-9) continue;
      const t = (ax * ey - ay * ex) / den;
      const s = (ax * dy - ay * dx) / den;
      if (t > 0 && s >= -1e-6 && s <= 1 + 1e-6 && t < best) best = t;
    }
    return best === Infinity ? 0 : best;
  }

  /** Layout of one node: size, shape and the polygon used to clip edges. */
  function nodeLayout(id, role) {
    const { w, h } = nodeSize(id, role);
    const shape = nodeShape(role, w, h);
    return { id, role, w, h, shape, poly: flatten(shape.outline) };
  }

  const ARROW_LENGTH = 9;
  const ARROW_HALF = 4.4;
  const GAP = 2;

  const CLEAR = 5;   // margin kept between a bent edge and the nodes it goes around

  /** Does the segment (x1, y1)-(x2, y2) enter the box of node o (centre o.x, o.y), padded? */
  function segmentHitsNode(x1, y1, x2, y2, o, pad = CLEAR) {
    const hw = o.layout.w / 2 + pad, hh = o.layout.h / 2 + pad;
    let t0 = 0, t1 = 1;
    const dx = x2 - x1, dy = y2 - y1;
    const p = [-dx, dx, -dy, dy];
    const q = [x1 - (o.x - hw), o.x + hw - x1, y1 - (o.y - hh), o.y + hh - y1];
    for (let i = 0; i < 4; i++) {
      if (Math.abs(p[i]) < 1e-12) {
        if (q[i] < 0) return false;
      } else {
        const r = q[i] / p[i];
        if (p[i] < 0) t0 = Math.max(t0, r);
        else t1 = Math.min(t1, r);
        if (t0 > t1) return false;
      }
    }
    return true;
  }

  /** Does the quadratic curve a -> (control q) -> b enter any of the nodes? */
  function curveHits(a, q, b, nodes, steps = 20) {
    let px = a.x, py = a.y;
    for (let i = 1; i <= steps; i++) {
      const t = i / steps, u = 1 - t;
      const x = u * u * a.x + 2 * u * t * q.x + t * t * b.x;
      const y = u * u * a.y + 2 * u * t * q.y + t * t * b.y;
      for (const o of nodes) if (segmentHitsNode(px, py, x, y, o)) return true;
      px = x;
      py = y;
    }
    return false;
  }

  /**
   * An edge between two placed nodes: its path `d` (path commands), the arrowhead triangle, and
   * the start, end and tip points. a, b are {x, y, layout}.
   *
   * With `others` (the other placed nodes, {x, y, layout}), an edge whose straight line would pass
   * through another node bends just enough to go around it, so W -> Y is never drawn through X
   * and read as W -> X -> Y. Without `others` the edge is straight.
   */
  function edgeGeometry(a, b, others = null) {
    const dx = b.x - a.x, dy = b.y - a.y;
    const len = Math.hypot(dx, dy) || 1;
    let ctrl = null;
    if (others && others.length) {
      const ida = a.layout && a.layout.id, idb = b.layout && b.layout.id;
      const nodes = others.filter((o) => o.layout && o.layout.id !== ida && o.layout.id !== idb);
      // the line runs between the two outlines, so test only the part outside them
      const ux0 = dx / len, uy0 = dy / len;
      const sa = rayDistance(a.layout.poly, ux0, uy0), sb = rayDistance(b.layout.poly, -ux0, -uy0);
      const blockers = nodes.filter((o) => segmentHitsNode(a.x + ux0 * sa, a.y + uy0 * sa, b.x - ux0 * sb, b.y - uy0 * sb, o));
      if (blockers.length) {
        const nx = -dy / len, ny = dx / len;
        const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
        // bend away from the blockers' side; when they sit on the line, spread edges over both
        // sides by a fixed hash of the pair, so parallel bends do not stack on one side
        const lean = blockers.reduce((s, o) => s + ((o.x - mx) * nx + (o.y - my) * ny), 0);
        let hash = 0;
        for (const ch of String(ida) + "\u0001" + String(idb)) hash = (hash * 31 + ch.charCodeAt(0)) | 0;
        const side = Math.abs(lean) > 1 ? (lean > 0 ? -1 : 1) : (hash & 1 ? 1 : -1);
        let best = null;
        for (const dev of [14, 20, 28, 36, 46, 58, 72, 90, 112, 140]) {
          for (const sgn of [side, -side]) {
            const q = { x: mx + nx * sgn * dev * 2, y: my + ny * sgn * dev * 2 };   // the curve's middle is half-way to q
            if (!curveHits(a, q, b, nodes)) { best = q; break; }
          }
          if (best) break;
        }
        ctrl = best || { x: mx + nx * side * 140 * 2, y: my + ny * side * 140 * 2 };
      }
    }
    // directions at the ends: towards the control point, or along the line
    const ax2 = ctrl ? ctrl.x : b.x, ay2 = ctrl ? ctrl.y : b.y;
    const bx1 = ctrl ? ctrl.x : a.x, by1 = ctrl ? ctrl.y : a.y;
    const la = Math.hypot(ax2 - a.x, ay2 - a.y) || 1, lb = Math.hypot(b.x - bx1, b.y - by1) || 1;
    const uax = (ax2 - a.x) / la, uay = (ay2 - a.y) / la;
    const ux = (b.x - bx1) / lb, uy = (b.y - by1) / lb;
    const da = rayDistance(a.layout.poly, uax, uay) + GAP;
    const db = rayDistance(b.layout.poly, -ux, -uy) + GAP;
    const sx = a.x + uax * da, sy = a.y + uay * da;
    const tx = b.x - ux * db, ty = b.y - uy * db;
    const hx = tx - ux * ARROW_LENGTH, hy = ty - uy * ARROW_LENGTH;
    const px = -uy * ARROW_HALF, py = ux * ARROW_HALF;
    const head = [["M", tx, ty], ["L", hx + px, hy + py], ["L", hx - px, hy - py], ["Z"]];
    // the line stops inside the arrowhead so its end is hidden by the fill
    const ex = tx - ux * ARROW_LENGTH * 0.7, ey = ty - uy * ARROW_LENGTH * 0.7;
    const d = ctrl
      ? [["M", sx, sy], ["C", sx + (2 / 3) * (ctrl.x - sx), sy + (2 / 3) * (ctrl.y - sy), ex + (2 / 3) * (ctrl.x - ex), ey + (2 / 3) * (ctrl.y - ey), ex, ey]]
      : [["M", sx, sy], ["L", ex, ey]];
    const hit = ctrl ? d.slice(0, 1).concat([["C", d[1][1], d[1][2], d[1][3], d[1][4], tx, ty]]) : [["M", sx, sy], ["L", tx, ty]];
    return { x1: sx, y1: sy, x2: ex, y2: ey, tipX: tx, tipY: ty, head, d, hit, curved: !!ctrl, visible: len > da + db + 1 };
  }

  function translate(cmds, x, y) {
    return cmds.map((c) => {
      if (c[0] === "Z") return c;
      const out = [c[0]];
      for (let i = 1; i < c.length; i += 2) out.push(c[i] + x, c[i + 1] + y);
      return out;
    });
  }

  function toSvgPath(cmds, digits = 2) {
    const f = (v) => +v.toFixed(digits);
    return cmds.map((c) => (c[0] === "Z" ? "Z" : c[0] + c.slice(1).map(f).join(" "))).join("");
  }

  MG.geometry = { LABEL_SIZE, HEIGHT, nodeLayout, nodeShape, edgeGeometry, segmentHitsNode, translate, toSvgPath, rayDistance, flatten };
})(globalThis.MG);
