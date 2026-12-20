import { iMatrix } from '../constants';
import type { Point } from '../Point';
import type { FabricObject as BaseFabricObject } from '../shapes/Object/Object';
import type { TMat2D } from '../typedefs';
import { createCanvasElement } from '../util/misc/dom';
import { parseColorToPremultipliedRGBA } from './colorUtils';
import { mat2dToMat3 } from './matrix';
import {
  ELLIPSE_FRAGMENT_SHADER,
  ROUNDED_RECT_FRAGMENT_SHADER,
  SHAPE_QUAD_VERTEX_SHADER,
  SOLID_COLOR_FRAGMENT_SHADER,
  SOLID_COLOR_VERTEX_SHADER,
} from './shaders/shapes';
import { extrudePolyline, type Point2D } from './triangulate';
import type { WebGLRenderer } from './WebGLRenderer';

export interface SelectionBoxRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ControlStyleOptions {
  borderColor?: string;
  borderScaleFactor?: number;
  borderDashArray?: number[] | null;
  cornerColor?: string;
  cornerStrokeColor?: string;
  cornerSize?: number;
  cornerStyle?: 'rect' | 'circle';
  transparentCorners?: boolean;
}

type CustomControlLike = {
  visible?: boolean;
  sizeX?: number;
  sizeY?: number;
  render?(
    ctx: CanvasRenderingContext2D,
    left: number,
    top: number,
    styleOverride: Record<string, unknown>,
    fabricObject: BaseFabricObject,
  ): void;
};

type InteractiveLikeObject = BaseFabricObject &
  ControlStyleOptions & {
    oCoords?: Record<string, Point & { x: number; y: number }>;
    controls?: Record<string, CustomControlLike>;
    getCoords?: () => Point[];
    isMoving?: boolean;
    hasBorders?: boolean;
    hasControls?: boolean;
  };

/**
 * Normalizes a drag-selection marquee box defined by two arbitrary pointer corners.
 */
export function computeSelectionBoxRect(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
): SelectionBoxRect {
  const x = Math.min(x1, x2);
  const y = Math.min(y1, y2);
  const width = Math.abs(x2 - x1);
  const height = Math.abs(y2 - y1);
  return { x, y, width, height };
}

/**
 * Splits a straight segment from `a` to `b` into dashed sub-segments according to `dashArray`.
 * When `dashArray` is empty or null, returns the single full segment.
 */
export function buildDashedSegments(
  a: Point2D,
  b: Point2D,
  dashArray?: readonly number[] | null,
): [Point2D, Point2D][] {
  if (!dashArray || dashArray.length === 0) {
    return [[a, b]];
  }
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const totalLen = Math.sqrt(dx * dx + dy * dy);
  if (totalLen <= 0.0001) {
    return [];
  }

  const ux = dx / totalLen;
  const uy = dy / totalLen;
  const segments: [Point2D, Point2D][] = [];
  let dist = 0;
  let patternIdx = 0;
  let draw = true;

  while (dist < totalLen) {
    const rawStep = Math.max(0.5, dashArray[patternIdx % dashArray.length]);
    const endDist = Math.min(totalLen, dist + rawStep);
    if (draw && endDist > dist) {
      segments.push([
        { x: a.x + ux * dist, y: a.y + uy * dist },
        { x: a.x + ux * endDist, y: a.y + uy * endDist },
      ]);
    }
    dist = endDist;
    patternIdx++;
    draw = !draw;
  }

  return segments;
}

/**
 * Pure WebGL2 renderer for selection marquee boxes, active object borders,
 * dashed borders, and corner/edge control handles.
 */
export class OverlayRenderer {
  readonly renderer: WebGLRenderer;
  private transformMat3 = new Float32Array(9);
  private dynamicVAO: WebGLVertexArrayObject | null = null;
  private dynamicBuffer: WebGLBuffer | null = null;
  private controlScratchCanvas: HTMLCanvasElement | null = null;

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
   * Draws a rectangular marquee drag-selection box in screen/canvas coordinates.
   */
  renderSelectionBox(
    rect: SelectionBoxRect,
    fillColor = 'rgba(100, 100, 255, 0.3)',
    borderColor = 'rgba(255, 255, 255, 0.8)',
    borderWidth = 1,
    dashArray?: readonly number[] | null,
  ): void {
    if (rect.width <= 0 && rect.height <= 0) return;

    const fill = parseColorToPremultipliedRGBA(fillColor);
    const stroke = parseColorToPremultipliedRGBA(borderColor);

    if (fill[3] > 0 && rect.width > 0 && rect.height > 0) {
      const { x, y, width, height } = rect;
      const verts = new Float32Array([
        x,
        y,
        x + width,
        y,
        x,
        y + height,
        x + width,
        y,
        x + width,
        y + height,
        x,
        y + height,
      ]);
      this.drawTriangles(verts, iMatrix, fill, 1);
    }

    if (stroke[3] > 0 && borderWidth > 0) {
      const corners: Point2D[] = [
        { x: rect.x, y: rect.y },
        { x: rect.x + rect.width, y: rect.y },
        { x: rect.x + rect.width, y: rect.y + rect.height },
        { x: rect.x, y: rect.y + rect.height },
      ];
      this.drawBorderLoop(corners, borderWidth, stroke, dashArray);
    }
  }

  /**
   * Renders an active object's border rectangle, rotation stalk, and control handles.
   */
  renderObjectControls(
    obj: InteractiveLikeObject,
    viewportTransform: TMat2D = iMatrix,
  ): void {
    const coords = obj.getCoords?.();
    if (!coords || coords.length < 4) {
      return;
    }

    const borderColor = parseColorToPremultipliedRGBA(
      obj.borderColor ?? 'rgb(178,204,255)',
    );
    const lineWidth = Math.max(1, obj.borderScaleFactor ?? 1);

    if (obj.hasBorders !== false && borderColor[3] > 0) {
      this.drawBorderLoop(
        coords,
        lineWidth,
        borderColor,
        obj.borderDashArray ?? null,
        viewportTransform,
      );
    }

    if (obj.hasControls === false || !obj.oCoords) {
      return;
    }

    const cornerSize = Math.max(2, obj.cornerSize ?? 13);
    const isCircle = obj.cornerStyle === 'circle';
    const transparent = obj.transparentCorners !== false;
    const cornerColor = obj.cornerColor || 'rgb(178,204,255)';
    const fill = transparent
      ? ([0, 0, 0, 0] as [number, number, number, number])
      : parseColorToPremultipliedRGBA(cornerColor);
    const stroke = transparent
      ? parseColorToPremultipliedRGBA(cornerColor)
      : parseColorToPremultipliedRGBA(obj.cornerStrokeColor || '');

    const oCoords = obj.oCoords;
    // Draw rotation stalk if mtr and mt exist.
    if (oCoords.mtr && oCoords.mt && borderColor[3] > 0) {
      const stalk = extrudePolyline(
        [oCoords.mt, oCoords.mtr],
        lineWidth,
        false,
      );
      this.drawTriangles(stalk, iMatrix, borderColor, 1);
    }

    const customControls: Array<{
      ctrl: CustomControlLike;
      x: number;
      y: number;
    }> = [];
    const standardControls: Array<{ x: number; y: number }> = [];

    for (const [key, pt] of Object.entries(oCoords)) {
      const ctrl = obj.controls?.[key];
      if (ctrl && ctrl.visible === false) continue;
      if (
        ctrl &&
        Object.prototype.hasOwnProperty.call(ctrl, 'render') &&
        typeof ctrl.render === 'function'
      ) {
        customControls.push({ ctrl, x: pt.x, y: pt.y });
        continue;
      }
      standardControls.push({ x: pt.x, y: pt.y });
    }

    if (customControls.length > 0) {
      this.drawCustomControlHandles(customControls, obj);
    }

    const strokeW = transparent
      ? Math.max(1, lineWidth)
      : obj.cornerStrokeColor
        ? 1
        : 0;
    for (const pt of standardControls) {
      this.drawControlHandle(
        pt.x,
        pt.y,
        cornerSize,
        isCircle,
        fill,
        stroke,
        strokeW,
      );
    }
  }

  private drawBorderLoop(
    corners: readonly Point2D[],
    lineWidth: number,
    color: [number, number, number, number],
    dashArray?: readonly number[] | null,
    transform: TMat2D = iMatrix,
  ): void {
    const count = corners.length;
    if (count < 2) return;

    if (!dashArray || dashArray.length === 0) {
      const verts = extrudePolyline(corners, lineWidth, true);
      this.drawTriangles(verts, transform, color, 1);
      return;
    }

    for (let i = 0; i < count; i++) {
      const a = corners[i];
      const b = corners[(i + 1) % count];
      const dashes = buildDashedSegments(a, b, dashArray);
      for (const seg of dashes) {
        const verts = extrudePolyline(seg, lineWidth, false);
        this.drawTriangles(verts, transform, color, 1);
      }
    }
  }

  private drawCustomControlHandles(
    entries: readonly { ctrl: CustomControlLike; x: number; y: number }[],
    obj: InteractiveLikeObject,
  ): void {
    const renderer = this.renderer;
    const dpr = renderer.dpr;
    const pixelW = Math.max(1, renderer.pixelWidth);
    const pixelH = Math.max(1, renderer.pixelHeight);
    const logicalW = pixelW / dpr;
    const logicalH = pixelH / dpr;

    if (!this.controlScratchCanvas) {
      this.controlScratchCanvas = createCanvasElement();
    }
    const canvas = this.controlScratchCanvas;
    if (canvas.width !== pixelW || canvas.height !== pixelH) {
      canvas.width = pixelW;
      canvas.height = pixelH;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return;
    }

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, pixelW, pixelH);
    ctx.scale(dpr, dpr);

    // Render custom controls in full viewport coordinates so controls that draw
    // cross-control lines (e.g. gradient vector line) are never clipped.
    for (const entry of entries) {
      entry.ctrl.render?.(ctx, entry.x, entry.y, {}, obj);
    }

    renderer.drawTexturedQuad(canvas, logicalW, logicalH, iMatrix, 1);
  }

  private drawControlHandle(
    cx: number,
    cy: number,
    size: number,
    isCircle: boolean,
    fill: [number, number, number, number],
    stroke: [number, number, number, number],
    strokeWidth: number,
  ): void {
    const gl = this.renderer.gl;
    const frag = isCircle
      ? ELLIPSE_FRAGMENT_SHADER
      : ROUNDED_RECT_FRAGMENT_SHADER;
    const compiled = this.renderer.resources.getProgram(
      SHAPE_QUAD_VERTEX_SHADER,
      frag,
    );

    const pad = strokeWidth + 4;
    const half = size * 0.5;
    mat2dToMat3([1, 0, 0, 1, cx, cy], this.transformMat3);

    gl.useProgram(compiled.program);
    gl.bindVertexArray(this.renderer.resources.unitQuadVAO);

    const locs = compiled.uniformLocations;
    const projLoc = locs.get('u_projection');
    const transformLoc = locs.get('u_transform');
    const sizeLoc = locs.get('u_paddedSize');
    const swLoc = locs.get('u_strokeWidth');
    const fcLoc = locs.get('u_fillColor');
    const scLoc = locs.get('u_strokeColor');
    const pfLoc = locs.get('u_paintFirstStroke');
    const opLoc = locs.get('u_opacity');

    if (projLoc) gl.uniformMatrix3fv(projLoc, false, this.renderer.projection);
    if (transformLoc)
      gl.uniformMatrix3fv(transformLoc, false, this.transformMat3);
    if (sizeLoc) gl.uniform2f(sizeLoc, size + pad, size + pad);
    if (swLoc) gl.uniform1f(swLoc, strokeWidth);
    if (fcLoc) gl.uniform4fv(fcLoc, fill);
    if (scLoc) gl.uniform4fv(scLoc, stroke);
    if (pfLoc) gl.uniform1i(pfLoc, 0);
    if (opLoc) gl.uniform1f(opLoc, 1);

    if (isCircle) {
      const radiiLoc = locs.get('u_radii');
      if (radiiLoc) gl.uniform2f(radiiLoc, half, half);
    } else {
      const halfLoc = locs.get('u_halfSize');
      const radiusLoc = locs.get('u_radius');
      if (halfLoc) gl.uniform2f(halfLoc, half, half);
      if (radiusLoc) gl.uniform2f(radiusLoc, 0, 0);
    }

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
  }

  private drawTriangles(
    vertices: Float32Array,
    transform: TMat2D,
    color: [number, number, number, number],
    opacity: number,
  ): void {
    if (vertices.length === 0 || !this.dynamicVAO || !this.dynamicBuffer) {
      return;
    }
    const gl = this.renderer.gl;
    const compiled = this.renderer.resources.getProgram(
      SOLID_COLOR_VERTEX_SHADER,
      SOLID_COLOR_FRAGMENT_SHADER,
    );

    gl.useProgram(compiled.program);
    gl.bindVertexArray(this.dynamicVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dynamicBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STREAM_DRAW);

    mat2dToMat3(transform, this.transformMat3);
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
