import { iMatrix } from '../constants';
import type { TMat2D } from '../typedefs';
import { parseColorToPremultipliedRGBA } from './colorUtils';
import { mat2dToMat3 } from './matrix';
import {
  SOLID_COLOR_FRAGMENT_SHADER,
  SOLID_COLOR_VERTEX_SHADER,
} from './shaders/shapes';
import { extrudePolyline, type Point2D } from './triangulate';
import type { WebGLRenderer } from './WebGLRenderer';

export interface BrushStrokeStyle {
  color?: string;
  width?: number;
  opacity?: number;
  decimate?: number;
  closed?: boolean;
}

/**
 * Decimates and smooths raw free-drawing pointer samples into a polyline using
 * quadratic midpoint subdivision, matching Fabric's `PencilBrush` curve feel.
 */
export function smoothBrushPoints(
  rawPoints: readonly Point2D[],
  decimate = 0.4,
  curveSegments = 4,
): Point2D[] {
  if (rawPoints.length <= 2) {
    return rawPoints.map((p) => ({ x: p.x, y: p.y }));
  }

  const decimated: Point2D[] = [rawPoints[0]];
  const minDistSq = decimate * decimate;
  for (let i = 1; i < rawPoints.length - 1; i++) {
    const prev = decimated[decimated.length - 1];
    const curr = rawPoints[i];
    const dx = curr.x - prev.x;
    const dy = curr.y - prev.y;
    if (dx * dx + dy * dy >= minDistSq) {
      decimated.push(curr);
    }
  }
  decimated.push(rawPoints[rawPoints.length - 1]);

  if (decimated.length <= 2) {
    return decimated;
  }

  const smoothed: Point2D[] = [decimated[0]];
  for (let i = 1; i < decimated.length - 1; i++) {
    const p0 = smoothed[smoothed.length - 1];
    const ctrl = decimated[i];
    const next = decimated[i + 1];
    const mid: Point2D = {
      x: (ctrl.x + next.x) * 0.5,
      y: (ctrl.y + next.y) * 0.5,
    };

    for (let s = 1; s <= curveSegments; s++) {
      const t = s / curveSegments;
      const mt = 1 - t;
      smoothed.push({
        x: mt * mt * p0.x + 2 * mt * t * ctrl.x + t * t * mid.x,
        y: mt * mt * p0.y + 2 * mt * t * ctrl.y + t * t * mid.y,
      });
    }
  }

  const last = decimated[decimated.length - 1];
  smoothed.push({ x: last.x, y: last.y });
  return smoothed;
}

/**
 * Builds a GPU triangle list for a free-drawing stroke from raw pointer samples.
 */
export function buildBrushStrokeMesh(
  rawPoints: readonly Point2D[],
  width: number,
  decimate = 0.4,
  closed = false,
): Float32Array {
  if (rawPoints.length < 2 || width <= 0) {
    return new Float32Array(0);
  }
  const smoothed = smoothBrushPoints(rawPoints, decimate);
  return extrudePolyline(smoothed, width, closed);
}

/**
 * Pure WebGL2 renderer for live free-drawing brush strokes (`PencilBrush` / `BaseBrush`).
 */
export class BrushRenderer {
  readonly renderer: WebGLRenderer;
  private transformMat3 = new Float32Array(9);
  private dynamicVAO: WebGLVertexArrayObject | null = null;
  private dynamicBuffer: WebGLBuffer | null = null;

  constructor(renderer: WebGLRenderer) {
    this.renderer = renderer;
    this.initGeometry();
  }

  private initGeometry(): void {
    const gl = this.renderer.gl;
    this.dynamicVAO = gl.createVertexArray();
    this.dynamicBuffer = gl.createBuffer();
    if (!this.dynamicVAO || !this.dynamicBuffer) {
      return;
    }
    gl.bindVertexArray(this.dynamicVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dynamicBuffer);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  /**
   * Renders a live stroke preview in WebGL2 using the active viewport transform.
   */
  renderStroke(
    points: readonly Point2D[],
    style: BrushStrokeStyle = {},
    viewportTransform: TMat2D = iMatrix,
  ): void {
    if (!this.dynamicVAO || !this.dynamicBuffer) return;

    const width = style.width ?? 1;
    const vertices = buildBrushStrokeMesh(
      points,
      width,
      style.decimate ?? 0.4,
      style.closed ?? false,
    );
    if (vertices.length === 0) return;

    const color = parseColorToPremultipliedRGBA(style.color ?? '#000000');
    const opacity = style.opacity ?? 1;
    if (color[3] <= 0 || opacity <= 0) return;

    const gl = this.renderer.gl;
    const compiled = this.renderer.resources.getProgram(
      SOLID_COLOR_VERTEX_SHADER,
      SOLID_COLOR_FRAGMENT_SHADER,
    );

    gl.useProgram(compiled.program);
    gl.bindVertexArray(this.dynamicVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dynamicBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STREAM_DRAW);

    mat2dToMat3(viewportTransform, this.transformMat3);
    const locs = compiled.uniformLocations;
    const projLoc = locs.get('u_projection');
    const transformLoc = locs.get('u_transform');
    const colorLoc = locs.get('u_color');
    const opLoc = locs.get('u_opacity');

    if (projLoc) gl.uniformMatrix3fv(projLoc, false, this.renderer.projection);
    if (transformLoc)
      gl.uniformMatrix3fv(transformLoc, false, this.transformMat3);
    if (colorLoc) gl.uniform4fv(colorLoc, color);
    if (opLoc) gl.uniform1f(opLoc, opacity);

    gl.drawArrays(gl.TRIANGLES, 0, vertices.length / 2);
    gl.bindVertexArray(null);
  }

  dispose(): void {
    const gl = this.renderer.gl;
    if (this.dynamicBuffer) {
      gl.deleteBuffer(this.dynamicBuffer);
      this.dynamicBuffer = null;
    }
    if (this.dynamicVAO) {
      gl.deleteVertexArray(this.dynamicVAO);
      this.dynamicVAO = null;
    }
  }
}
