export interface Point2D {
  x: number;
  y: number;
}

function signedArea(points: readonly Point2D[]): number {
  let area = 0;
  for (let i = 0, n = points.length; i < n; i++) {
    const a = points[i];
    const b = points[(i + 1) % n];
    area += a.x * b.y - b.x * a.y;
  }
  return area * 0.5;
}

function cross(a: Point2D, b: Point2D, c: Point2D): number {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

function pointInTriangle(
  p: Point2D,
  a: Point2D,
  b: Point2D,
  c: Point2D,
): boolean {
  const c1 = cross(a, b, p);
  const c2 = cross(b, c, p);
  const c3 = cross(c, a, p);
  const hasNeg = c1 < 0 || c2 < 0 || c3 < 0;
  const hasPos = c1 > 0 || c2 > 0 || c3 > 0;
  return !(hasNeg && hasPos);
}

function dedupePolygonPoints(points: readonly Point2D[]): Point2D[] {
  const epsSq = 1e-8;
  const out: Point2D[] = [];
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (out.length === 0) {
      out.push(p);
      continue;
    }
    const prev = out[out.length - 1];
    const dx = p.x - prev.x;
    const dy = p.y - prev.y;
    if (dx * dx + dy * dy > epsSq) {
      out.push(p);
    }
  }
  while (out.length > 1) {
    const first = out[0];
    const last = out[out.length - 1];
    const dx = last.x - first.x;
    const dy = last.y - first.y;
    if (dx * dx + dy * dy <= epsSq) {
      out.pop();
    } else {
      break;
    }
  }
  return out;
}

/**
 * Triangulates a simple 2D polygon using ear clipping.
 * Returns a flat `Float32Array` of `(x, y)` pairs suitable for `gl.TRIANGLES`.
 */
export function triangulatePolygon(
  rawPoints: readonly Point2D[],
): Float32Array {
  const points = dedupePolygonPoints(rawPoints);
  const n = points.length;
  if (n < 3) {
    return new Float32Array(0);
  }

  // Ensure consistent CCW winding for ear test.
  const indices = Array.from({ length: n }, (_, i) => i);
  if (signedArea(points) < 0) {
    indices.reverse();
  }

  const out: number[] = [];
  let guard = n * n;

  while (indices.length > 3 && guard-- > 0) {
    let clipped = false;
    const len = indices.length;
    for (let i = 0; i < len; i++) {
      const prev = points[indices[(i - 1 + len) % len]];
      const curr = points[indices[i]];
      const next = points[indices[(i + 1) % len]];

      if (cross(prev, curr, next) <= 0) {
        continue;
      }

      let containsOther = false;
      for (let j = 0; j < len; j++) {
        if (j === i || j === (i - 1 + len) % len || j === (i + 1) % len) {
          continue;
        }
        if (pointInTriangle(points[indices[j]], prev, curr, next)) {
          containsOther = true;
          break;
        }
      }

      if (!containsOther) {
        out.push(prev.x, prev.y, curr.x, curr.y, next.x, next.y);
        indices.splice(i, 1);
        clipped = true;
        break;
      }
    }
    if (!clipped) {
      break;
    }
  }

  if (indices.length === 3) {
    const a = points[indices[0]];
    const b = points[indices[1]];
    const c = points[indices[2]];
    out.push(a.x, a.y, b.x, b.y, c.x, c.y);
  }

  return new Float32Array(out);
}

export type StrokeLineCap = 'butt' | 'round' | 'square';
export type StrokeLineJoin = 'miter' | 'round' | 'bevel';

export interface ExtrudePolylineOptions {
  lineCap?: StrokeLineCap;
  lineJoin?: StrokeLineJoin;
  miterLimit?: number;
}

interface StrokeSegment {
  p1: Point2D;
  p2: Point2D;
  ux: number;
  uy: number;
  nx: number;
  ny: number;
}

function pushArcFan(
  out: number[],
  cx: number,
  cy: number,
  radius: number,
  startAngle: number,
  deltaAngle: number,
  steps: number,
): void {
  let px = cx + Math.cos(startAngle) * radius;
  let py = cy + Math.sin(startAngle) * radius;
  for (let i = 1; i <= steps; i++) {
    const a = startAngle + (deltaAngle * i) / steps;
    const nx = cx + Math.cos(a) * radius;
    const ny = cy + Math.sin(a) * radius;
    out.push(cx, cy, px, py, nx, ny);
    px = nx;
    py = ny;
  }
}

function pushJoin(
  out: number[],
  s1: StrokeSegment,
  s2: StrokeSegment,
  half: number,
  lineJoin: StrokeLineJoin,
  miterLimit: number,
): void {
  const c = s1.ux * s2.uy - s1.uy * s2.ux;
  // Collinear (same direction) — nothing to join.
  if (Math.abs(c) < 1e-6) {
    if (s1.ux * s2.ux + s1.uy * s2.uy < 0 && lineJoin === 'round') {
      // Exact 180-degree reversal: draw a full semicircle cap.
      const cx = s1.p2.x;
      const cy = s1.p2.y;
      const startAngle = Math.atan2(-s1.ny, -s1.nx);
      const steps = Math.max(8, Math.min(24, Math.ceil(half * 0.5)));
      pushArcFan(out, cx, cy, half, startAngle, Math.PI, steps);
    }
    return;
  }

  const cx = s1.p2.x;
  const cy = s1.p2.y;
  // In Y-down screen space: c > 0 turns clockwise, outer corner is on -n side.
  const sign = c > 0 ? -1 : 1;
  const v1x = cx + sign * s1.nx;
  const v1y = cy + sign * s1.ny;
  const v2x = cx + sign * s2.nx;
  const v2y = cy + sign * s2.ny;

  if (lineJoin === 'round') {
    const a1 = Math.atan2(v1y - cy, v1x - cx);
    const a2 = Math.atan2(v2y - cy, v2x - cx);
    let da = a2 - a1;
    while (da <= -Math.PI) da += Math.PI * 2;
    while (da > Math.PI) da -= Math.PI * 2;
    const steps = Math.max(
      2,
      Math.min(24, Math.ceil(Math.abs(da) / (Math.PI / 8))),
    );
    pushArcFan(out, cx, cy, half, a1, da, steps);
    return;
  }

  if (lineJoin === 'miter') {
    // Intersect line (v1 + t * u1) with line (v2 + s * u2).
    const t = ((v2x - v1x) * s2.uy - (v2y - v1y) * s2.ux) / c;
    const mx = v1x + t * s1.ux;
    const my = v1y + t * s1.uy;
    const mdx = mx - cx;
    const mdy = my - cy;
    const miterDist = Math.sqrt(mdx * mdx + mdy * mdy);
    if (miterDist <= miterLimit * half && Number.isFinite(miterDist)) {
      out.push(cx, cy, v1x, v1y, mx, my);
      out.push(cx, cy, mx, my, v2x, v2y);
      return;
    }
  }

  // Bevel join (and miter fallback when limit is exceeded).
  out.push(cx, cy, v1x, v1y, v2x, v2y);
}

/**
 * Extrudes a polyline/polygon outline into triangles of thickness `strokeWidth`
 * suitable for `gl.TRIANGLES`.
 */
export function extrudePolyline(
  points: readonly Point2D[],
  strokeWidth: number,
  closed = false,
  options?: ExtrudePolylineOptions,
): Float32Array {
  const n = points.length;
  if (n < 2 || strokeWidth <= 0) {
    return new Float32Array(0);
  }
  const half = strokeWidth * 0.5;
  const segCount = closed ? n : n - 1;
  const segments: StrokeSegment[] = [];
  const out: number[] = [];

  for (let i = 0; i < segCount; i++) {
    const p1 = points[i];
    const p2 = points[(i + 1) % n];
    const dx = p2.x - p1.x;
    const dy = p2.y - p1.y;
    const len = Math.sqrt(dx * dx + dy * dy);
    if (len < 1e-6) {
      continue;
    }
    const ux = dx / len;
    const uy = dy / len;
    const nx = -uy * half;
    const ny = ux * half;

    segments.push({ p1, p2, ux, uy, nx, ny });

    const ax = p1.x + nx;
    const ay = p1.y + ny;
    const bx = p1.x - nx;
    const by = p1.y - ny;
    const cx = p2.x + nx;
    const cy = p2.y + ny;
    const dxp = p2.x - nx;
    const dyp = p2.y - ny;

    out.push(ax, ay, bx, by, cx, cy);
    out.push(cx, cy, bx, by, dxp, dyp);
  }

  if (segments.length === 0) {
    return new Float32Array(0);
  }

  const lineJoin = options?.lineJoin;
  if (lineJoin) {
    const miterLimit = options?.miterLimit ?? 4;
    const joinCount = closed ? segments.length : segments.length - 1;
    for (let i = 0; i < joinCount; i++) {
      const s1 = segments[i];
      const s2 = segments[(i + 1) % segments.length];
      pushJoin(out, s1, s2, half, lineJoin, miterLimit);
    }
  }

  if (!closed) {
    const lineCap = options?.lineCap ?? 'butt';
    if (lineCap === 'round') {
      const steps = Math.max(8, Math.min(24, Math.ceil(half * 0.5)));
      const first = segments[0];
      const startAngle = Math.atan2(first.ny, first.nx);
      pushArcFan(out, first.p1.x, first.p1.y, half, startAngle, Math.PI, steps);

      const last = segments[segments.length - 1];
      const endAngle = Math.atan2(-last.ny, -last.nx);
      pushArcFan(out, last.p2.x, last.p2.y, half, endAngle, Math.PI, steps);
    } else if (lineCap === 'square') {
      const first = segments[0];
      const ex1 = first.p1.x - first.ux * half;
      const ey1 = first.p1.y - first.uy * half;
      out.push(
        ex1 + first.nx,
        ey1 + first.ny,
        ex1 - first.nx,
        ey1 - first.ny,
        first.p1.x + first.nx,
        first.p1.y + first.ny,
      );
      out.push(
        first.p1.x + first.nx,
        first.p1.y + first.ny,
        ex1 - first.nx,
        ey1 - first.ny,
        first.p1.x - first.nx,
        first.p1.y - first.ny,
      );

      const last = segments[segments.length - 1];
      const ex2 = last.p2.x + last.ux * half;
      const ey2 = last.p2.y + last.uy * half;
      out.push(
        last.p2.x + last.nx,
        last.p2.y + last.ny,
        last.p2.x - last.nx,
        last.p2.y - last.ny,
        ex2 + last.nx,
        ey2 + last.ny,
      );
      out.push(
        ex2 + last.nx,
        ey2 + last.ny,
        last.p2.x - last.nx,
        last.p2.y - last.ny,
        ex2 - last.nx,
        ey2 - last.ny,
      );
    }
  }

  return new Float32Array(out);
}
