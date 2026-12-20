import { iMatrix } from '../constants';
import type { FabricObject as BaseFabricObject } from '../shapes/Object/Object';
import type { TMat2D } from '../typedefs';
import { multiplyTransformMatrices } from '../util/misc/matrix';
import { mat2dToMat3 } from './matrix';
import {
  SOLID_COLOR_FRAGMENT_SHADER,
  SOLID_COLOR_VERTEX_SHADER,
} from './shaders/shapes';
import type { WebGLRenderer } from './WebGLRenderer';

export const MAX_PICKABLE_OBJECT_ID = 0xffffff;

/**
 * Encodes a 1-based object ID (`1..16777215`) into an 8-bit RGB tuple.
 * ID `0` is reserved for empty background (no hit).
 */
export function encodeObjectIdToRGB(id: number): [number, number, number] {
  const clamped = Math.max(0, Math.min(MAX_PICKABLE_OBJECT_ID, id | 0));
  const r = (clamped >> 16) & 0xff;
  const g = (clamped >> 8) & 0xff;
  const b = clamped & 0xff;
  return [r, g, b];
}

/**
 * Encodes a 1-based object ID into a normalized `[0..1]` RGBA float tuple for GL uniforms.
 */
export function encodeObjectIdToNormalizedRGBA(
  id: number,
): [number, number, number, number] {
  const [r, g, b] = encodeObjectIdToRGB(id);
  return [r / 255, g / 255, b / 255, 1];
}

/**
 * Decodes an 8-bit RGB pixel read from the picking framebuffer back into an object ID.
 * Returns `0` when no object was hit.
 */
export function decodeRGBToObjectId(r: number, g: number, b: number): number {
  return ((r & 0xff) << 16) | ((g & 0xff) << 8) | (b & 0xff);
}

/**
 * Converts a logical canvas Y coordinate (top-down) into a WebGL framebuffer Y coordinate (bottom-up).
 */
export function logicalToGLPixelCoord(
  x: number,
  y: number,
  dpr: number,
  targetHeight: number,
): { px: number; py: number } {
  const px = Math.floor(x * dpr);
  const py = targetHeight - 1 - Math.floor(y * dpr);
  return { px, py };
}

/**
 * Pure WebGL2 color-ID object picker replacing Fabric's 2D `pixelFindContext`.
 * Renders pickable objects into an offscreen FBO with unique 24-bit RGB IDs and
 * performs a 1×1 `gl.readPixels` query at the pointer coordinates.
 */
export class HitTestPicker {
  readonly renderer: WebGLRenderer;
  private transformMat3 = new Float32Array(9);
  private quadVAO: WebGLVertexArrayObject | null = null;
  private quadBuffer: WebGLBuffer | null = null;
  private pixelBuf = new Uint8Array(4);

  constructor(renderer: WebGLRenderer) {
    this.renderer = renderer;
    this.initQuadGeometry();
  }

  private initQuadGeometry(): void {
    const gl = this.renderer.gl;
    this.quadVAO = gl.createVertexArray();
    this.quadBuffer = gl.createBuffer();
    if (!this.quadVAO || !this.quadBuffer) {
      return;
    }
    gl.bindVertexArray(this.quadVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuffer);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  /**
   * Picks the topmost visible object under logical canvas coordinates `(x, y)`.
   */
  pickObject(
    objects: readonly BaseFabricObject[],
    x: number,
    y: number,
    viewportTransform: TMat2D = iMatrix,
  ): BaseFabricObject | undefined {
    const renderer = this.renderer;
    const gl = renderer.gl;
    const w = Math.max(1, renderer.pixelWidth);
    const h = Math.max(1, renderer.pixelHeight);

    const { px, py } = logicalToGLPixelCoord(x, y, renderer.dpr, h);
    if (px < 0 || py < 0 || px >= w || py >= h) {
      return undefined;
    }

    const pickRT = renderer.resources.acquireRenderTarget(w, h);
    const prevTarget = renderer.activeRenderTarget;
    const prevBlend = gl.isEnabled(gl.BLEND);

    try {
      renderer.bindRenderTarget(pickRT);
      gl.disable(gl.BLEND);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      const compiled = renderer.resources.getProgram(
        SOLID_COLOR_VERTEX_SHADER,
        SOLID_COLOR_FRAGMENT_SHADER,
      );
      gl.useProgram(compiled.program);
      const locs = compiled.uniformLocations;
      const projLoc = locs.get('u_projection');
      const transformLoc = locs.get('u_transform');
      const colorLoc = locs.get('u_color');
      const opLoc = locs.get('u_opacity');

      if (projLoc) gl.uniformMatrix3fv(projLoc, false, renderer.projection);
      if (opLoc) gl.uniform1f(opLoc, 1);

      const idMap: (BaseFabricObject | undefined)[] = [undefined];
      for (const obj of objects) {
        if (!obj || !obj.visible) continue;
        const id = idMap.length;
        if (id > MAX_PICKABLE_OBJECT_ID) break;
        idMap.push(obj);

        const worldMatrix = multiplyTransformMatrices(
          viewportTransform,
          obj.calcOwnMatrix(),
        );
        const color = encodeObjectIdToNormalizedRGBA(id);
        mat2dToMat3(worldMatrix, this.transformMat3);
        if (transformLoc) {
          gl.uniformMatrix3fv(transformLoc, false, this.transformMat3);
        }
        if (colorLoc) {
          gl.uniform4fv(colorLoc, color);
        }
        this.drawObjectHitQuad(obj);
      }

      gl.readPixels(px, py, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, this.pixelBuf);
      const hitId = decodeRGBToObjectId(
        this.pixelBuf[0],
        this.pixelBuf[1],
        this.pixelBuf[2],
      );
      return idMap[hitId];
    } finally {
      if (prevBlend) gl.enable(gl.BLEND);
      renderer.bindRenderTarget(prevTarget);
      renderer.resources.releaseRenderTarget(pickRT);
    }
  }

  private drawObjectHitQuad(obj: BaseFabricObject): void {
    if (!this.quadVAO || !this.quadBuffer) return;
    const gl = this.renderer.gl;
    const hw = Math.max(0, (obj.width ?? 0) * 0.5);
    const hh = Math.max(0, (obj.height ?? 0) * 0.5);
    const vertices = new Float32Array([-hw, -hh, hw, -hh, -hw, hh, hw, hh]);
    gl.bindVertexArray(this.quadVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STREAM_DRAW);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
  }

  dispose(): void {
    const gl = this.renderer.gl;
    if (this.quadBuffer) {
      gl.deleteBuffer(this.quadBuffer);
      this.quadBuffer = null;
    }
    if (this.quadVAO) {
      gl.deleteVertexArray(this.quadVAO);
      this.quadVAO = null;
    }
  }
}
