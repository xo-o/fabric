import { iMatrix } from '../constants';
import type { StaticCanvas } from '../canvas/StaticCanvas';
import { FabricObject as BaseFabricObject } from '../shapes/Object/Object';
import type { TMat2D } from '../typedefs';
import { FabricError } from '../util/internals/console';
import { createCanvasElement } from '../util/misc/dom';
import {
  invertTransform,
  multiplyTransformMatrices,
} from '../util/misc/matrix';
import { applyCompositeOperation } from './blending';
import { parseColorToPremultipliedRGBA } from './colorUtils';
import {
  createGaussianBlurEffects,
  createMaskCompositeEffect,
  createShadowTintEffect,
  getPatternRepeatModeId,
  type PatternRepeatString,
} from './effects';
import {
  PATTERN_FILL_FRAGMENT_SHADER,
  PATTERN_FILL_VERTEX_SHADER,
} from './shaders/effects';
import { mat2dToMat3 } from './matrix';
import { OverlayRenderer } from './overlayRenderer';
import type { ShaderEffect } from './ShaderEffect';
import {
  buildGradientRampData,
  GRADIENT_FRAGMENT_SHADER,
  GRADIENT_VERTEX_SHADER,
  isGradientLike,
  type GradientLike,
} from './shaders/gradients';
import {
  CROP_QUAD_VERTEX_SHADER,
  ELLIPSE_FRAGMENT_SHADER,
  LINE_FRAGMENT_SHADER,
  ROUNDED_RECT_FRAGMENT_SHADER,
  SHAPE_QUAD_VERTEX_SHADER,
  SOLID_COLOR_FRAGMENT_SHADER,
  SOLID_COLOR_VERTEX_SHADER,
  TRIANGLE_FRAGMENT_SHADER,
} from './shaders/shapes';
import { DEFAULT_PASS_FRAGMENT_SHADER } from './ShaderEffect';
import { TextTextureCache, type TextLikeObject } from './textRenderer';
import {
  extrudePolyline,
  triangulatePolygon,
  type Point2D,
} from './triangulate';
import type { GLTextureSource, RenderTarget } from './types';
import type { WebGLRenderer } from './WebGLRenderer';

type AnyObject = BaseFabricObject & {
  type?: string;
  _objects?: BaseFabricObject[];
  getElement?: () => GLTextureSource | null;
  cropX?: number;
  cropY?: number;
  _cropGhost?: boolean;
  borderColor?: string;
  borderScaleFactor?: number;
  rx?: number;
  ry?: number;
  radius?: number;
  points?: Point2D[];
  pathOffset?: Point2D;
  path?: (string | number)[][];
  calcLinePoints?: () => { x1: number; y1: number; x2: number; y2: number };
  _render?: (ctx: CanvasRenderingContext2D) => void;
  _setFillStyles?: (ctx: CanvasRenderingContext2D, decl: AnyObject) => void;
  _setStrokeStyles?: (ctx: CanvasRenderingContext2D, decl: AnyObject) => void;
};

const LINE_CAP_MAP: Record<string, number> = {
  butt: 0,
  round: 1,
  square: 2,
};

interface PatternLike {
  source?: GLTextureSource | null;
  repeat?: PatternRepeatString;
  offsetX?: number;
  offsetY?: number;
  patternTransform?: TMat2D | null;
}

function isPatternLike(value: unknown): value is PatternLike {
  return (
    typeof value === 'object' &&
    value !== null &&
    'source' in value &&
    (value as PatternLike).source != null &&
    'repeat' in value
  );
}

function getSourceDimensions(source: GLTextureSource): {
  width: number;
  height: number;
} {
  if ('naturalWidth' in source && source.naturalWidth > 0) {
    return { width: source.naturalWidth, height: source.naturalHeight };
  }
  return {
    width: Math.max(1, source.width || 1),
    height: Math.max(1, source.height || 1),
  };
}

/**
 * Pure WebGL2 scene and object renderer for Fabric.js objects.
 *
 * Supports:
 * - Basic shapes via anti-aliased SDF shaders: `Rect`, `Circle`, `Ellipse`, `Line`, `Triangle`
 * - `Polygon`, `Polyline`, `Path` via ear-clipping fill and extruded stroke geometry
 * - `FabricImage` via GPU-cropped textured quads (`u_uvRect`)
 * - `Group` / `ActiveSelection` via transform recursion or pooled FBO pass (for group shaders/opacity)
 * - Per-object `object.shaders[]` and global `canvas.shaders[]` via ping-pong FBO passes
 */
interface GroupCacheEntry {
  target: RenderTarget;
  localW: number;
  localH: number;
  dpr: number;
}

interface PathGeometryCacheEntry {
  key: string;
  commandsRef: (string | number)[][];
  subpaths: FlattenedSubpath[];
  fillable: FlattenedSubpath[];
  fillTris: Float32Array[];
  strokeTris: Float32Array[];
}

export class SceneRenderer {
  readonly renderer: WebGLRenderer;
  readonly textCache: TextTextureCache;
  readonly overlayRenderer: OverlayRenderer;
  private transformMat3 = new Float32Array(9);
  private gradTransformMat3 = new Float32Array(9);
  private gradientRamps = new WeakMap<
    object,
    { texture: WebGLTexture; key: string }
  >();
  private ownedRampTextures = new Set<WebGLTexture>();
  private groupCaches = new WeakMap<object, GroupCacheEntry>();
  private ownedGroupTargets = new Set<RenderTarget>();
  private pathGeometryCache = new WeakMap<object, PathGeometryCacheEntry>();
  private dynamicBuffer: WebGLBuffer | null = null;
  private dynamicVAO: WebGLVertexArrayObject | null = null;
  private customScratchCanvas: HTMLCanvasElement | null = null;

  constructor(renderer: WebGLRenderer) {
    this.renderer = renderer;
    this.textCache = new TextTextureCache(renderer.gl);
    this.overlayRenderer = new OverlayRenderer(renderer);
    this.initDynamicGeometry();
  }

  private initDynamicGeometry(): void {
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
   * Renders a `StaticCanvas` scene purely on WebGL2, applying global `canvas.shaders`
   * after all objects are rendered.
   */
  renderCanvas(canvas: StaticCanvas, timeSeconds?: number): void {
    if (timeSeconds !== undefined) {
      this.renderer.setFrameTime(timeSeconds);
    }

    const vpt = canvas.viewportTransform ?? iMatrix;
    const objects = canvas.getObjects();
    const bg = parseColorToPremultipliedRGBA(canvas.backgroundColor, 1);

    const drawTopLevel = () => {
      const objectSet = new Set<BaseFabricObject>(objects);
      for (const obj of objects) {
        if (!obj || !obj.visible) continue;
        // Skip children whose parent group/ActiveSelection is also in the draw list.
        if (obj.group && objectSet.has(obj.group)) continue;
        const parentMatrix = obj.group
          ? multiplyTransformMatrices(vpt, obj.group.calcTransformMatrix())
          : vpt;
        this.renderObject(obj, parentMatrix, 1);
      }
    };

    this.renderer.renderWithGlobalShaders(canvas.shaders, () => {
      this.renderer.clear(bg[0], bg[1], bg[2], bg[3]);
      if (canvas.clipPath) {
        this.renderWithClipPath(canvas.clipPath, vpt, drawTopLevel);
      } else {
        drawTopLevel();
      }
    });
  }

  /**
   * Renders a single `FabricObject` into the currently bound target.
   */
  renderObject(
    obj: BaseFabricObject,
    parentTransform: TMat2D = iMatrix,
    parentOpacity = 1,
  ): void {
    if (!obj.visible) {
      return;
    }

    const effectiveOpacity = parentOpacity * (obj.opacity ?? 1);
    if (effectiveOpacity <= 0) {
      return;
    }

    const worldMatrix = multiplyTransformMatrices(
      parentTransform,
      obj.calcOwnMatrix(),
    );

    const activeShaders = obj.shaders?.filter((s) => s.enabled && s.passes > 0);
    const hasShadow = Boolean(obj.shadow && obj.shadow.color);
    const hasClip = Boolean(obj.clipPath);
    const compositeOp = obj.globalCompositeOperation ?? 'source-over';

    if (hasClip && obj.clipPath) {
      const clipObj = obj.clipPath;
      const clipParent = obj.clipPath.absolutePositioned
        ? parentTransform
        : worldMatrix;
      this.renderWithClipPath(clipObj, clipParent, () => {
        if (hasShadow) {
          this.renderShadow(obj, worldMatrix, effectiveOpacity);
        }
        applyCompositeOperation(this.renderer.gl, compositeOp);
        if (activeShaders && activeShaders.length > 0) {
          this.renderObjectWithShaders(
            obj,
            worldMatrix,
            effectiveOpacity,
            activeShaders,
          );
        } else {
          this.dispatchObject(obj, worldMatrix, effectiveOpacity);
        }
        applyCompositeOperation(this.renderer.gl, 'source-over');
      });
      return;
    }

    if (hasShadow) {
      this.renderShadow(obj, worldMatrix, effectiveOpacity);
    }

    applyCompositeOperation(this.renderer.gl, compositeOp);
    if (activeShaders && activeShaders.length > 0) {
      this.renderObjectWithShaders(
        obj,
        worldMatrix,
        effectiveOpacity,
        activeShaders,
      );
    } else {
      this.dispatchObject(obj, worldMatrix, effectiveOpacity);
    }
    if (compositeOp !== 'source-over') {
      applyCompositeOperation(this.renderer.gl, 'source-over');
    }
  }

  private renderShadow(
    obj: BaseFabricObject,
    worldMatrix: TMat2D,
    opacity: number,
  ): void {
    const shadow = obj.shadow;
    if (!shadow || !shadow.color) {
      return;
    }

    const renderer = this.renderer;
    const blur = Math.max(0, shadow.blur ?? 0);
    const pad = Math.ceil(blur * 2) + (obj.strokeWidth ?? 0) * 0.5 + 4;
    const localW = Math.max(1, (obj.width ?? 1) + pad * 2);
    const localH = Math.max(1, (obj.height ?? 1) + pad * 2);
    const fboW = Math.max(1, Math.round(localW * renderer.dpr));
    const fboH = Math.max(1, Math.round(localH * renderer.dpr));

    const prevTarget = renderer.activeRenderTarget;
    const silhouetteRT = renderer.resources.acquireRenderTarget(fboW, fboH);
    let shadowRT: RenderTarget | null = null;

    try {
      renderer.bindRenderTarget(silhouetteRT);
      renderer.clear(0, 0, 0, 0);
      this.dispatchObject(obj, [1, 0, 0, 1, localW * 0.5, localH * 0.5], 1);

      const shadowEffects: ShaderEffect[] = [
        createShadowTintEffect(shadow.color, 1),
        ...(blur > 0 ? createGaussianBlurEffects(blur * renderer.dpr) : []),
      ];

      shadowRT = renderer.applyShaderChain(
        silhouetteRT.texture,
        fboW,
        fboH,
        shadowEffects,
        undefined,
        1,
      );

      renderer.bindRenderTarget(prevTarget);
      const offsetMatrix = multiplyTransformMatrices(worldMatrix, [
        1,
        0,
        0,
        1,
        -localW * 0.5 + (shadow.offsetX ?? 0),
        -localH * 0.5 + (shadow.offsetY ?? 0),
      ]);
      renderer.drawTexturedQuad(
        shadowRT.texture,
        localW,
        localH,
        offsetMatrix,
        opacity,
      );
    } finally {
      renderer.resources.releaseRenderTarget(silhouetteRT);
      if (shadowRT) {
        renderer.resources.releaseRenderTarget(shadowRT);
      }
      renderer.bindRenderTarget(prevTarget);
    }
  }

  private renderWithClipPath(
    clipPath: BaseFabricObject,
    clipParentTransform: TMat2D,
    drawContent: () => void,
  ): void {
    const renderer = this.renderer;
    const prevTarget = renderer.activeRenderTarget;
    const w = prevTarget ? prevTarget.width : Math.max(1, renderer.pixelWidth);
    const h = prevTarget
      ? prevTarget.height
      : Math.max(1, renderer.pixelHeight);

    const contentRT = renderer.resources.acquireRenderTarget(w, h);
    const maskRT = renderer.resources.acquireRenderTarget(w, h);
    let maskedRT: RenderTarget | null = null;

    try {
      renderer.bindRenderTarget(contentRT);
      renderer.clear(0, 0, 0, 0);
      drawContent();

      renderer.bindRenderTarget(maskRT);
      renderer.clear(0, 0, 0, 0);
      this.renderObject(clipPath, clipParentTransform, 1);

      const maskEffect = createMaskCompositeEffect(
        maskRT.texture,
        Boolean(clipPath.inverted),
      );
      maskedRT = renderer.applyShaderChain(
        contentRT.texture,
        w,
        h,
        [maskEffect],
        undefined,
        1,
      );

      renderer.bindRenderTarget(prevTarget);
      applyCompositeOperation(renderer.gl, 'source-over');
      const logicalW = w / renderer.dpr;
      const logicalH = h / renderer.dpr;
      renderer.drawTexturedQuad(
        maskedRT.texture,
        logicalW,
        logicalH,
        iMatrix,
        1,
      );
    } finally {
      renderer.resources.releaseRenderTarget(contentRT);
      renderer.resources.releaseRenderTarget(maskRT);
      if (maskedRT) {
        renderer.resources.releaseRenderTarget(maskedRT);
      }
      renderer.bindRenderTarget(prevTarget);
    }
  }

  private renderObjectWithShaders(
    obj: BaseFabricObject,
    worldMatrix: TMat2D,
    opacity: number,
    shaders: readonly ShaderEffect[],
  ): void {
    const renderer = this.renderer;
    const padding = shaders.reduce((max, s) => Math.max(max, s.padding), 0);
    const strokePad = (obj.strokeWidth ?? 0) * 0.5;
    const localW = Math.max(1, (obj.width ?? 1) + (strokePad + padding) * 2);
    const localH = Math.max(1, (obj.height ?? 1) + (strokePad + padding) * 2);

    const fboW = Math.max(1, Math.round(localW * renderer.dpr));
    const fboH = Math.max(1, Math.round(localH * renderer.dpr));

    const prevTarget = renderer.activeRenderTarget;
    const objectRT = renderer.resources.acquireRenderTarget(fboW, fboH);
    let outputRT: RenderTarget | null = null;

    try {
      // Render object centered in local FBO coordinates with identity scale/rotation.
      renderer.bindRenderTarget(objectRT);
      renderer.clear(0, 0, 0, 0);
      const localTransform: TMat2D = [1, 0, 0, 1, localW * 0.5, localH * 0.5];
      this.dispatchObject(obj, localTransform, 1);

      outputRT = renderer.applyShaderChain(
        objectRT.texture,
        fboW,
        fboH,
        shaders,
        undefined,
        1,
      );

      // Composite filtered result back onto parent target using worldMatrix.
      renderer.bindRenderTarget(prevTarget);
      const offsetMatrix = multiplyTransformMatrices(worldMatrix, [
        1,
        0,
        0,
        1,
        -localW * 0.5,
        -localH * 0.5,
      ]);
      renderer.drawTexturedQuad(
        outputRT.texture,
        localW,
        localH,
        offsetMatrix,
        opacity,
      );
    } finally {
      renderer.resources.releaseRenderTarget(objectRT);
      if (outputRT) {
        renderer.resources.releaseRenderTarget(outputRT);
      }
      renderer.bindRenderTarget(prevTarget);
    }
  }

  private dispatchObject(
    obj: AnyObject,
    worldMatrix: TMat2D,
    opacity: number,
  ): void {
    const type = (obj.type ?? '').toLowerCase();

    if (
      type === 'group' ||
      type === 'activeselection' ||
      Array.isArray(obj._objects)
    ) {
      this.renderGroup(obj, worldMatrix, opacity);
      return;
    }

    if (type === 'image' && typeof obj.getElement === 'function') {
      this.renderImage(obj, worldMatrix, opacity);
      return;
    }

    if (type === 'rect') {
      this.renderRect(obj, worldMatrix, opacity);
      return;
    }

    if (type === 'circle' || type === 'ellipse') {
      this.renderEllipse(obj, worldMatrix, opacity);
      return;
    }

    if (type === 'line') {
      this.renderLine(obj, worldMatrix, opacity);
      return;
    }

    if (type === 'triangle') {
      this.renderTriangle(obj, worldMatrix, opacity);
      return;
    }

    if (type === 'polygon' || type === 'polyline') {
      this.renderPolygonOrPolyline(
        obj,
        worldMatrix,
        opacity,
        type === 'polygon',
      );
      return;
    }

    if (type === 'path' && Array.isArray(obj.path)) {
      this.renderPath(obj, worldMatrix, opacity);
      return;
    }

    if (type === 'text' || type === 'i-text' || type === 'textbox') {
      this.renderText(obj, worldMatrix, opacity);
      return;
    }

    if (
      typeof obj._render === 'function' &&
      obj._render !== BaseFabricObject.prototype._render
    ) {
      this.renderCustomObject(obj, worldMatrix, opacity);
    }
  }

  private renderCustomObject(
    obj: AnyObject,
    worldMatrix: TMat2D,
    opacity: number,
  ): void {
    const renderer = this.renderer;
    const dpr = renderer.dpr;
    const strokePad = obj.stroke ? (obj.strokeWidth ?? 0) * 0.5 : 0;
    const pad = Math.ceil(strokePad + 4);
    const logicalWidth = Math.max(1, (obj.width ?? 1) + pad * 2);
    const logicalHeight = Math.max(1, (obj.height ?? 1) + pad * 2);

    if (!this.customScratchCanvas) {
      this.customScratchCanvas = createCanvasElement();
    }
    const canvas = this.customScratchCanvas;
    const pixelW = Math.max(1, Math.round(logicalWidth * dpr));
    const pixelH = Math.max(1, Math.round(logicalHeight * dpr));
    if (canvas.width !== pixelW || canvas.height !== pixelH) {
      canvas.width = pixelW;
      canvas.height = pixelH;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx || !obj._render) {
      return;
    }

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, pixelW, pixelH);
    ctx.scale(dpr, dpr);
    ctx.translate(logicalWidth * 0.5, logicalHeight * 0.5);
    obj._setFillStyles?.(ctx, obj);
    obj._setStrokeStyles?.(ctx, obj);
    obj._render(ctx);

    const centered = multiplyTransformMatrices(worldMatrix, [
      1,
      0,
      0,
      1,
      -logicalWidth * 0.5,
      -logicalHeight * 0.5,
    ]);
    renderer.drawTexturedQuad(
      canvas,
      logicalWidth,
      logicalHeight,
      centered,
      opacity,
    );
  }

  private renderText(
    obj: TextLikeObject,
    worldMatrix: TMat2D,
    opacity: number,
  ): void {
    const renderer = this.renderer;
    const cached = this.textCache.getOrRasterize(obj, renderer.dpr, (canvas) =>
      renderer.resources.uploadTexture(canvas),
    );
    if (!cached) {
      return;
    }

    const centered = multiplyTransformMatrices(worldMatrix, [
      1,
      0,
      0,
      1,
      -cached.logicalWidth * 0.5,
      -cached.logicalHeight * 0.5,
    ]);
    renderer.drawTexturedQuad(
      cached.texture,
      cached.logicalWidth,
      cached.logicalHeight,
      centered,
      opacity,
    );
    // Selection highlight and blinking caret are currently rendered by
    // IText.renderCursorOrSelection() on contextTop; avoid double-drawing
    // stale rects on the lower WebGL2 canvas until contextTop is retired.
  }

  private drawSolidRect(
    x: number,
    y: number,
    w: number,
    h: number,
    worldMatrix: TMat2D,
    color: [number, number, number, number],
    opacity: number,
  ): void {
    const verts = new Float32Array([
      x,
      y,
      x + w,
      y,
      x,
      y + h,
      x + w,
      y,
      x + w,
      y + h,
      x,
      y + h,
    ]);
    this.drawTriangles(verts, worldMatrix, color, opacity);
  }

  private renderGroup(
    obj: AnyObject,
    worldMatrix: TMat2D,
    opacity: number,
  ): void {
    const children = obj._objects;
    if (!children || children.length === 0) {
      return;
    }

    const type = (obj.type ?? '').toLowerCase();
    const canCache =
      type !== 'activeselection' &&
      obj.objectCaching !== false &&
      (obj.width ?? 0) > 0 &&
      (obj.height ?? 0) > 0;

    if (canCache) {
      const renderer = this.renderer;
      const dpr = renderer.dpr;
      const pad = 4;
      const localW = Math.max(1, (obj.width ?? 1) + pad * 2);
      const localH = Math.max(1, (obj.height ?? 1) + pad * 2);
      const maxDim = 2048;
      const fboW = Math.max(1, Math.min(maxDim, Math.round(localW * dpr)));
      const fboH = Math.max(1, Math.min(maxDim, Math.round(localH * dpr)));
      const cacheDpr = Math.min(fboW / localW, fboH / localH);

      let entry = this.groupCaches.get(obj);
      const childDirty = children.some((c) => c && c.dirty);
      const needsRebuild =
        !entry ||
        obj.dirty ||
        childDirty ||
        entry.target.width !== fboW ||
        entry.target.height !== fboH ||
        entry.localW !== localW ||
        entry.localH !== localH ||
        entry.dpr !== dpr;

      if (needsRebuild) {
        if (
          entry &&
          (entry.target.width !== fboW || entry.target.height !== fboH)
        ) {
          this.ownedGroupTargets.delete(entry.target);
          renderer.resources.releaseRenderTarget(entry.target);
          entry = undefined;
        }
        const target =
          entry?.target ?? renderer.resources.acquireRenderTarget(fboW, fboH);
        if (entry) {
          entry.localW = localW;
          entry.localH = localH;
          entry.dpr = dpr;
        } else {
          entry = { target, localW, localH, dpr };
          this.groupCaches.set(obj, entry);
          this.ownedGroupTargets.add(target);
        }

        const prevTarget = renderer.activeRenderTarget;
        const prevDpr = renderer.dpr;
        try {
          renderer.dpr = cacheDpr;
          renderer.bindRenderTarget(target);
          renderer.clear(0, 0, 0, 0);
          const localCenter: TMat2D = [1, 0, 0, 1, localW * 0.5, localH * 0.5];
          for (const child of children) {
            if (!child || !child.visible) continue;
            this.renderObject(child, localCenter, 1);
            child.dirty = false;
          }
          obj.dirty = false;
        } finally {
          renderer.dpr = prevDpr;
          renderer.bindRenderTarget(prevTarget);
        }
      }

      const centered = multiplyTransformMatrices(worldMatrix, [
        1,
        0,
        0,
        1,
        -localW * 0.5,
        -localH * 0.5,
      ]);
      renderer.drawTexturedQuad(
        entry!.target.texture,
        localW,
        localH,
        centered,
        opacity,
      );
      return;
    }

    // Uncached path: draw children directly with composed worldMatrix.
    for (const child of children) {
      if (!child || !child.visible) continue;
      this.renderObject(child, worldMatrix, opacity);
    }
  }

  private renderImage(
    obj: AnyObject,
    worldMatrix: TMat2D,
    opacity: number,
  ): void {
    const element = obj.getElement?.();
    if (!element) return;

    const renderer = this.renderer;
    const gl = renderer.gl;
    const width = obj.width ?? 0;
    const height = obj.height ?? 0;
    if (width <= 0 || height <= 0) return;

    const srcW =
      (element as HTMLImageElement).naturalWidth ||
      (element as HTMLCanvasElement).width ||
      width;
    const srcH =
      (element as HTMLImageElement).naturalHeight ||
      (element as HTMLCanvasElement).height ||
      height;

    const cropX = obj.cropX ?? 0;
    const cropY = obj.cropY ?? 0;

    // External textures use UNPACK_FLIP_Y_WEBGL=true, so top=v1, bottom=v0.
    const u0 = cropX / Math.max(1, srcW);
    const u1 = (cropX + width) / Math.max(1, srcW);
    const vTop = 1 - cropY / Math.max(1, srcH);
    const vBottom = 1 - (cropY + height) / Math.max(1, srcH);

    const texture = renderer.resources.uploadTexture(element);

    // Draw full uncropped ghost image behind the active crop window (crop mode).
    if (obj._cropGhost && srcW > 0 && srcH > 0) {
      const ghostTransform = multiplyTransformMatrices(worldMatrix, [
        1,
        0,
        0,
        1,
        -width * 0.5 - cropX,
        -height * 0.5 - cropY,
      ]);
      renderer.drawTexturedQuad(
        texture,
        srcW,
        srcH,
        ghostTransform,
        opacity * 0.5,
      );

      const borderColor = parseColorToPremultipliedRGBA(
        obj.borderColor ?? 'rgb(178,204,255)',
      );
      if (borderColor[3] > 0) {
        const scaleX = Math.max(0.001, Math.abs(obj.scaleX ?? 1));
        const bw = (obj.borderScaleFactor ?? 1) / scaleX;
        const gx = -width * 0.5 - cropX;
        const gy = -height * 0.5 - cropY;
        const loop = extrudePolyline(
          [
            { x: gx, y: gy },
            { x: gx + srcW, y: gy },
            { x: gx + srcW, y: gy + srcH },
            { x: gx, y: gy + srcH },
          ],
          bw,
          true,
        );
        this.drawTriangles(loop, worldMatrix, borderColor, opacity * 0.5);
      }
    }

    const compiled = renderer.resources.getProgram(
      CROP_QUAD_VERTEX_SHADER,
      DEFAULT_PASS_FRAGMENT_SHADER,
    );

    const centeredTransform = multiplyTransformMatrices(worldMatrix, [
      1,
      0,
      0,
      1,
      -width * 0.5,
      -height * 0.5,
    ]);

    gl.useProgram(compiled.program);
    gl.bindVertexArray(renderer.resources.unitQuadVAO);

    const projLoc = compiled.uniformLocations.get('u_projection');
    const transformLoc = compiled.uniformLocations.get('u_transform');
    const sizeLoc = compiled.uniformLocations.get('u_size');
    const uvRectLoc = compiled.uniformLocations.get('u_uvRect');
    const opacityLoc = compiled.uniformLocations.get('u_opacity');
    const texLoc = compiled.uniformLocations.get('u_texture');

    mat2dToMat3(centeredTransform, this.transformMat3);
    if (projLoc) gl.uniformMatrix3fv(projLoc, false, renderer.projection);
    if (transformLoc)
      gl.uniformMatrix3fv(transformLoc, false, this.transformMat3);
    if (sizeLoc) gl.uniform2f(sizeLoc, width, height);
    if (uvRectLoc) gl.uniform4f(uvRectLoc, u0, vBottom, u1, vTop);
    if (opacityLoc) gl.uniform1f(opacityLoc, opacity);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    if (texLoc) gl.uniform1i(texLoc, 0);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
  }

  private renderRect(
    obj: AnyObject,
    worldMatrix: TMat2D,
    opacity: number,
  ): void {
    const w = obj.width ?? 0;
    const h = obj.height ?? 0;
    const strokeWidth = obj.stroke ? (obj.strokeWidth ?? 0) : 0;
    const pad = strokeWidth + 4;
    const grad = isGradientLike(obj.fill) ? obj.fill : null;
    const pat = !grad && isPatternLike(obj.fill) ? obj.fill : null;
    const fill =
      grad || pat
        ? ([0, 0, 0, 0] as [number, number, number, number])
        : parseColorToPremultipliedRGBA(obj.fill);
    const stroke = parseColorToPremultipliedRGBA(obj.stroke);

    if (grad || pat) {
      const drawMask = (maskMatrix: TMat2D) =>
        this.drawSDFShape(
          ROUNDED_RECT_FRAGMENT_SHADER,
          maskMatrix,
          w + pad,
          h + pad,
          0,
          [1, 1, 1, 1],
          [0, 0, 0, 0],
          false,
          1,
          (gl, locs) => {
            const halfLoc = locs.get('u_halfSize');
            const radiusLoc = locs.get('u_radius');
            if (halfLoc) gl.uniform2f(halfLoc, w * 0.5, h * 0.5);
            if (radiusLoc) gl.uniform2f(radiusLoc, obj.rx ?? 0, obj.ry ?? 0);
          },
        );
      const drawFill = () =>
        grad
          ? this.renderGradientFill(
              grad,
              w,
              h,
              pad,
              worldMatrix,
              opacity,
              drawMask,
            )
          : this.renderPatternFill(
              pat!,
              w,
              h,
              pad,
              worldMatrix,
              opacity,
              drawMask,
            );
      const drawStroke = () => {
        if (strokeWidth <= 0 || stroke[3] <= 0) return;
        this.drawSDFShape(
          ROUNDED_RECT_FRAGMENT_SHADER,
          worldMatrix,
          w + pad,
          h + pad,
          strokeWidth,
          [0, 0, 0, 0],
          stroke,
          false,
          opacity,
          (gl, locs) => {
            const halfLoc = locs.get('u_halfSize');
            const radiusLoc = locs.get('u_radius');
            if (halfLoc) gl.uniform2f(halfLoc, w * 0.5, h * 0.5);
            if (radiusLoc) gl.uniform2f(radiusLoc, obj.rx ?? 0, obj.ry ?? 0);
          },
        );
      };
      if (obj.paintFirst === 'stroke') {
        drawStroke();
        drawFill();
      } else {
        drawFill();
        drawStroke();
      }
      return;
    }

    this.drawSDFShape(
      ROUNDED_RECT_FRAGMENT_SHADER,
      worldMatrix,
      w + pad,
      h + pad,
      strokeWidth,
      fill,
      stroke,
      obj.paintFirst === 'stroke',
      opacity,
      (gl, locs) => {
        const halfLoc = locs.get('u_halfSize');
        const radiusLoc = locs.get('u_radius');
        if (halfLoc) gl.uniform2f(halfLoc, w * 0.5, h * 0.5);
        if (radiusLoc) gl.uniform2f(radiusLoc, obj.rx ?? 0, obj.ry ?? 0);
      },
    );
  }

  private renderEllipse(
    obj: AnyObject,
    worldMatrix: TMat2D,
    opacity: number,
  ): void {
    const rx = obj.type === 'circle' ? (obj.radius ?? 0) : (obj.rx ?? 0);
    const ry = obj.type === 'circle' ? (obj.radius ?? 0) : (obj.ry ?? 0);
    const strokeWidth = obj.stroke ? (obj.strokeWidth ?? 0) : 0;
    const pad = strokeWidth + 4;
    const grad = isGradientLike(obj.fill) ? obj.fill : null;
    const pat = !grad && isPatternLike(obj.fill) ? obj.fill : null;
    const fill =
      grad || pat
        ? ([0, 0, 0, 0] as [number, number, number, number])
        : parseColorToPremultipliedRGBA(obj.fill);
    const stroke = parseColorToPremultipliedRGBA(obj.stroke);

    if (grad || pat) {
      const drawMask = (maskMatrix: TMat2D) =>
        this.drawSDFShape(
          ELLIPSE_FRAGMENT_SHADER,
          maskMatrix,
          rx * 2 + pad,
          ry * 2 + pad,
          0,
          [1, 1, 1, 1],
          [0, 0, 0, 0],
          false,
          1,
          (gl, locs) => {
            const radiiLoc = locs.get('u_radii');
            if (radiiLoc) gl.uniform2f(radiiLoc, rx, ry);
          },
        );
      const drawFill = () =>
        grad
          ? this.renderGradientFill(
              grad,
              rx * 2,
              ry * 2,
              pad,
              worldMatrix,
              opacity,
              drawMask,
            )
          : this.renderPatternFill(
              pat!,
              rx * 2,
              ry * 2,
              pad,
              worldMatrix,
              opacity,
              drawMask,
            );
      const drawStroke = () => {
        if (strokeWidth <= 0 || stroke[3] <= 0) return;
        this.drawSDFShape(
          ELLIPSE_FRAGMENT_SHADER,
          worldMatrix,
          rx * 2 + pad,
          ry * 2 + pad,
          strokeWidth,
          [0, 0, 0, 0],
          stroke,
          false,
          opacity,
          (gl, locs) => {
            const radiiLoc = locs.get('u_radii');
            if (radiiLoc) gl.uniform2f(radiiLoc, rx, ry);
          },
        );
      };
      if (obj.paintFirst === 'stroke') {
        drawStroke();
        drawFill();
      } else {
        drawFill();
        drawStroke();
      }
      return;
    }

    this.drawSDFShape(
      ELLIPSE_FRAGMENT_SHADER,
      worldMatrix,
      rx * 2 + pad,
      ry * 2 + pad,
      strokeWidth,
      fill,
      stroke,
      obj.paintFirst === 'stroke',
      opacity,
      (gl, locs) => {
        const radiiLoc = locs.get('u_radii');
        if (radiiLoc) gl.uniform2f(radiiLoc, rx, ry);
      },
    );
  }

  private renderLine(
    obj: AnyObject,
    worldMatrix: TMat2D,
    opacity: number,
  ): void {
    const pts =
      typeof obj.calcLinePoints === 'function'
        ? obj.calcLinePoints()
        : {
            x1: -(obj.width ?? 0) * 0.5,
            y1: -(obj.height ?? 0) * 0.5,
            x2: (obj.width ?? 0) * 0.5,
            y2: (obj.height ?? 0) * 0.5,
          };
    const strokeWidth = obj.stroke ? (obj.strokeWidth ?? 1) : 0;
    if (strokeWidth <= 0) return;

    const stroke = parseColorToPremultipliedRGBA(obj.stroke);
    const pad = strokeWidth + 4;
    const w = Math.abs(pts.x2 - pts.x1) + pad;
    const h = Math.abs(pts.y2 - pts.y1) + pad;
    const cap = LINE_CAP_MAP[obj.strokeLineCap ?? 'butt'] ?? 0;

    const gl = this.renderer.gl;
    const compiled = this.renderer.resources.getProgram(
      SHAPE_QUAD_VERTEX_SHADER,
      LINE_FRAGMENT_SHADER,
    );

    gl.useProgram(compiled.program);
    gl.bindVertexArray(this.renderer.resources.unitQuadVAO);
    mat2dToMat3(worldMatrix, this.transformMat3);

    const locs = compiled.uniformLocations;
    const projLoc = locs.get('u_projection');
    const transformLoc = locs.get('u_transform');
    const sizeLoc = locs.get('u_paddedSize');
    const p1Loc = locs.get('u_p1');
    const p2Loc = locs.get('u_p2');
    const swLoc = locs.get('u_strokeWidth');
    const scLoc = locs.get('u_strokeColor');
    const capLoc = locs.get('u_lineCap');
    const opLoc = locs.get('u_opacity');

    if (projLoc) gl.uniformMatrix3fv(projLoc, false, this.renderer.projection);
    if (transformLoc)
      gl.uniformMatrix3fv(transformLoc, false, this.transformMat3);
    if (sizeLoc) gl.uniform2f(sizeLoc, w, h);
    if (p1Loc) gl.uniform2f(p1Loc, pts.x1, pts.y1);
    if (p2Loc) gl.uniform2f(p2Loc, pts.x2, pts.y2);
    if (swLoc) gl.uniform1f(swLoc, strokeWidth);
    if (scLoc) gl.uniform4fv(scLoc, stroke);
    if (capLoc) gl.uniform1i(capLoc, cap);
    if (opLoc) gl.uniform1f(opLoc, opacity);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
  }

  private renderTriangle(
    obj: AnyObject,
    worldMatrix: TMat2D,
    opacity: number,
  ): void {
    const w = obj.width ?? 0;
    const h = obj.height ?? 0;
    const strokeWidth = obj.stroke ? (obj.strokeWidth ?? 0) : 0;
    const pad = strokeWidth + 4;
    const fill = parseColorToPremultipliedRGBA(obj.fill);
    const stroke = parseColorToPremultipliedRGBA(obj.stroke);

    this.drawSDFShape(
      TRIANGLE_FRAGMENT_SHADER,
      worldMatrix,
      w + pad,
      h + pad,
      strokeWidth,
      fill,
      stroke,
      obj.paintFirst === 'stroke',
      opacity,
      (gl, locs) => {
        const halfLoc = locs.get('u_halfSize');
        if (halfLoc) gl.uniform2f(halfLoc, w * 0.5, h * 0.5);
      },
    );
  }

  private renderPolygonOrPolyline(
    obj: AnyObject,
    worldMatrix: TMat2D,
    opacity: number,
    closed: boolean,
  ): void {
    const rawPoints = obj.points;
    if (!rawPoints || rawPoints.length < 2) return;

    const ox = obj.pathOffset?.x ?? 0;
    const oy = obj.pathOffset?.y ?? 0;
    const points = rawPoints.map((p) => ({ x: p.x - ox, y: p.y - oy }));

    const pat = isPatternLike(obj.fill) ? obj.fill : null;
    const fill = pat
      ? ([0, 0, 0, 0] as [number, number, number, number])
      : parseColorToPremultipliedRGBA(obj.fill);
    const stroke = parseColorToPremultipliedRGBA(obj.stroke);
    const strokeWidth = obj.stroke ? (obj.strokeWidth ?? 0) : 0;

    const drawFill = () => {
      if (points.length < 3) return;
      const tris = triangulatePolygon(points);
      if (pat) {
        const w = Math.max(1, obj.width ?? 1);
        const h = Math.max(1, obj.height ?? 1);
        const pad = strokeWidth + 4;
        this.renderPatternFill(pat, w, h, pad, worldMatrix, opacity, (m) =>
          this.drawTriangles(tris, m, [1, 1, 1, 1], 1),
        );
        return;
      }
      if (fill[3] > 0) {
        this.drawTriangles(tris, worldMatrix, fill, opacity);
      }
    };
    const drawStroke = () => {
      if (stroke[3] > 0 && strokeWidth > 0) {
        this.drawTriangles(
          extrudePolyline(points, strokeWidth, closed, {
            lineCap: obj.strokeLineCap,
            lineJoin: obj.strokeLineJoin,
            miterLimit: obj.strokeMiterLimit,
          }),
          worldMatrix,
          stroke,
          opacity,
        );
      }
    };

    if (obj.paintFirst === 'stroke') {
      drawStroke();
      drawFill();
    } else {
      drawFill();
      drawStroke();
    }
  }

  private getOrBuildPathGeometry(obj: AnyObject): PathGeometryCacheEntry {
    const commands = obj.path as (string | number)[][];
    const ox = obj.pathOffset?.x ?? 0;
    const oy = obj.pathOffset?.y ?? 0;
    const strokeWidth = obj.stroke ? (obj.strokeWidth ?? 0) : 0;
    const lineCap = obj.strokeLineCap ?? 'butt';
    const lineJoin = obj.strokeLineJoin ?? 'miter';
    const miterLimit = obj.strokeMiterLimit ?? 4;
    const key = `${commands.length}|${ox}|${oy}|${strokeWidth}|${lineCap}|${lineJoin}|${miterLimit}`;

    const cached = this.pathGeometryCache.get(obj);
    if (cached && cached.key === key && cached.commandsRef === commands) {
      return cached;
    }

    const subpaths = flattenPathCommands(commands, ox, oy);
    const fillable = subpaths.filter((sp) => sp.points.length >= 3);
    const fillTris = fillable.map((sp) => triangulatePolygon(sp.points));
    const strokeOpts = { lineCap, lineJoin, miterLimit };
    const strokeTris =
      strokeWidth > 0
        ? subpaths.map((sp) =>
            sp.points.length >= 2
              ? extrudePolyline(sp.points, strokeWidth, sp.closed, strokeOpts)
              : new Float32Array(0),
          )
        : [];

    const entry: PathGeometryCacheEntry = {
      key,
      commandsRef: commands,
      subpaths,
      fillable,
      fillTris,
      strokeTris,
    };
    this.pathGeometryCache.set(obj, entry);
    return entry;
  }

  private renderPath(
    obj: AnyObject,
    worldMatrix: TMat2D,
    opacity: number,
  ): void {
    const geom = this.getOrBuildPathGeometry(obj);
    const { fillable, fillTris, strokeTris } = geom;
    const fillPat = isPatternLike(obj.fill) ? obj.fill : null;
    const strokePat = isPatternLike(obj.stroke) ? obj.stroke : null;
    const fill = fillPat
      ? ([0, 0, 0, 0] as [number, number, number, number])
      : parseColorToPremultipliedRGBA(obj.fill);
    const stroke = strokePat
      ? ([0, 0, 0, 0] as [number, number, number, number])
      : parseColorToPremultipliedRGBA(obj.stroke);
    const strokeWidth = obj.stroke ? (obj.strokeWidth ?? 0) : 0;

    const drawFill = () => {
      if (!fillPat && fill[3] <= 0) return;
      if (fillable.length === 0) return;
      if (fillPat) {
        const w = Math.max(1, obj.width ?? 1);
        const h = Math.max(1, obj.height ?? 1);
        const pad = strokeWidth + 4;
        this.renderPatternFill(
          fillPat,
          w,
          h,
          pad,
          worldMatrix,
          opacity,
          (m) => {
            for (const tris of fillTris) {
              this.drawTriangles(tris, m, [1, 1, 1, 1], 1);
            }
          },
        );
        return;
      }
      if (fillable.length > 1 && !this.renderer.activeRenderTarget) {
        this.drawMultiSubpathFillWithStencil(
          fillable,
          worldMatrix,
          fill,
          opacity,
        );
        return;
      }
      for (const tris of fillTris) {
        this.drawTriangles(tris, worldMatrix, fill, opacity);
      }
    };
    const drawStroke = () => {
      if ((!strokePat && stroke[3] <= 0) || strokeWidth <= 0) return;
      if (strokePat) {
        const w = Math.max(1, obj.width ?? 1);
        const h = Math.max(1, obj.height ?? 1);
        const pad = strokeWidth + 4;
        this.renderPatternFill(
          strokePat,
          w,
          h,
          pad,
          worldMatrix,
          opacity,
          (m) => {
            for (const tris of strokeTris) {
              this.drawTriangles(tris, m, [1, 1, 1, 1], 1);
            }
          },
        );
        return;
      }
      for (const tris of strokeTris) {
        this.drawTriangles(tris, worldMatrix, stroke, opacity);
      }
    };

    if (obj.paintFirst === 'stroke') {
      drawStroke();
      drawFill();
    } else {
      drawFill();
      drawStroke();
    }
  }

  private drawSDFShape(
    fragmentSource: string,
    worldMatrix: TMat2D,
    paddedWidth: number,
    paddedHeight: number,
    strokeWidth: number,
    fillColor: [number, number, number, number],
    strokeColor: [number, number, number, number],
    paintFirstStroke: boolean,
    opacity: number,
    bindExtra: (
      gl: WebGL2RenderingContext,
      locs: Map<string, WebGLUniformLocation | null>,
    ) => void,
  ): void {
    const gl = this.renderer.gl;
    const compiled = this.renderer.resources.getProgram(
      SHAPE_QUAD_VERTEX_SHADER,
      fragmentSource,
    );

    gl.useProgram(compiled.program);
    gl.bindVertexArray(this.renderer.resources.unitQuadVAO);
    mat2dToMat3(worldMatrix, this.transformMat3);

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
    if (sizeLoc) gl.uniform2f(sizeLoc, paddedWidth, paddedHeight);
    if (swLoc) gl.uniform1f(swLoc, strokeWidth);
    if (fcLoc) gl.uniform4fv(fcLoc, fillColor);
    if (scLoc) gl.uniform4fv(scLoc, strokeColor);
    if (pfLoc) gl.uniform1i(pfLoc, paintFirstStroke ? 1 : 0);
    if (opLoc) gl.uniform1f(opLoc, opacity);

    bindExtra(gl, locs);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
  }

  private drawMultiSubpathFillWithStencil(
    subpaths: readonly FlattenedSubpath[],
    worldMatrix: TMat2D,
    color: [number, number, number, number],
    opacity: number,
  ): void {
    const gl = this.renderer.gl;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    const fanCoords: number[] = [];

    for (const sp of subpaths) {
      const pts = sp.points;
      const p0 = pts[0];
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        if (p.x < minX) minX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.x > maxX) maxX = p.x;
        if (p.y > maxY) maxY = p.y;
      }
      for (let i = 1; i < pts.length - 1; i++) {
        const a = pts[i];
        const b = pts[i + 1];
        fanCoords.push(p0.x, p0.y, a.x, a.y, b.x, b.y);
      }
    }

    if (fanCoords.length === 0 || !Number.isFinite(minX)) {
      return;
    }

    gl.clear(gl.STENCIL_BUFFER_BIT);
    gl.enable(gl.STENCIL_TEST);
    gl.colorMask(false, false, false, false);
    gl.stencilFunc(gl.ALWAYS, 0, 0xff);
    gl.stencilOp(gl.KEEP, gl.KEEP, gl.INVERT);

    this.drawTriangles(new Float32Array(fanCoords), worldMatrix, color, 1);

    gl.colorMask(true, true, true, true);
    gl.stencilFunc(gl.NOTEQUAL, 0, 0xff);
    gl.stencilOp(gl.ZERO, gl.ZERO, gl.ZERO);

    this.drawSolidRect(
      minX - 1,
      minY - 1,
      maxX - minX + 2,
      maxY - minY + 2,
      worldMatrix,
      color,
      opacity,
    );

    gl.disable(gl.STENCIL_TEST);
  }

  private drawTriangles(
    vertices: Float32Array,
    worldMatrix: TMat2D,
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

    mat2dToMat3(worldMatrix, this.transformMat3);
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

  private getOrCreateGradientRamp(grad: GradientLike): WebGLTexture {
    const key = grad.colorStops.map((s) => `${s.offset}:${s.color}`).join('|');
    const cached = this.gradientRamps.get(grad);
    if (cached && cached.key === key) {
      return cached.texture;
    }
    const gl = this.renderer.gl;
    const tex = cached?.texture ?? gl.createTexture();
    if (!tex) {
      throw new FabricError('Failed to create WebGL2 gradient ramp texture.');
    }
    const data = buildGradientRampData(grad.colorStops, 256);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA8,
      256,
      1,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      data,
    );
    if (!cached) {
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      this.ownedRampTextures.add(tex);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.gradientRamps.set(grad, { texture: tex, key });
    return tex;
  }

  private renderPatternFill(
    pat: PatternLike,
    shapeW: number,
    shapeH: number,
    pad: number,
    worldMatrix: TMat2D,
    opacity: number,
    drawMask: (maskMatrix: TMat2D) => void,
  ): void {
    const source = pat.source;
    if (!source) return;

    const localW = Math.max(1, shapeW + pad);
    const localH = Math.max(1, shapeH + pad);
    const renderer = this.renderer;
    const gl = renderer.gl;
    const fboW = Math.max(1, Math.round(localW * renderer.dpr));
    const fboH = Math.max(1, Math.round(localH * renderer.dpr));

    const prevTarget = renderer.activeRenderTarget;
    const maskRT = renderer.resources.acquireRenderTarget(fboW, fboH);

    try {
      renderer.bindRenderTarget(maskRT);
      renderer.clear(0, 0, 0, 0);
      drawMask([1, 0, 0, 1, localW * 0.5, localH * 0.5]);

      renderer.bindRenderTarget(prevTarget);
      const patTex = renderer.resources.uploadTexture(source);
      const patSize = getSourceDimensions(source);
      const compiled = renderer.resources.getProgram(
        PATTERN_FILL_VERTEX_SHADER,
        PATTERN_FILL_FRAGMENT_SHADER,
      );

      const ox = (pat.offsetX ?? 0) - shapeW * 0.5;
      const oy = (pat.offsetY ?? 0) - shapeH * 0.5;
      const offsetMat: TMat2D = [1, 0, 0, 1, ox, oy];
      const patMat = pat.patternTransform
        ? multiplyTransformMatrices(offsetMat, pat.patternTransform)
        : offsetMat;
      const invPat = invertTransform(patMat);

      gl.useProgram(compiled.program);
      gl.bindVertexArray(renderer.resources.unitQuadVAO);
      mat2dToMat3(worldMatrix, this.transformMat3);
      mat2dToMat3(invPat, this.gradTransformMat3);

      const locs = compiled.uniformLocations;
      const projLoc = locs.get('u_projection');
      const transformLoc = locs.get('u_transform');
      const sizeLoc = locs.get('u_size');
      const invLoc = locs.get('u_patternInverseTransform');
      const patSizeLoc = locs.get('u_patternSize');
      const repeatLoc = locs.get('u_repeatMode');
      const opLoc = locs.get('u_opacity');
      const patTexLoc = locs.get('u_patternTexture');
      const maskTexLoc = locs.get('u_maskTexture');

      if (projLoc) gl.uniformMatrix3fv(projLoc, false, renderer.projection);
      if (transformLoc)
        gl.uniformMatrix3fv(transformLoc, false, this.transformMat3);
      if (sizeLoc) gl.uniform2f(sizeLoc, localW, localH);
      if (invLoc) gl.uniformMatrix3fv(invLoc, false, this.gradTransformMat3);
      if (patSizeLoc) gl.uniform2f(patSizeLoc, patSize.width, patSize.height);
      if (repeatLoc)
        gl.uniform1i(repeatLoc, getPatternRepeatModeId(pat.repeat));
      if (opLoc) gl.uniform1f(opLoc, opacity);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, patTex);
      if (patTexLoc) gl.uniform1i(patTexLoc, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, maskRT.texture);
      if (maskTexLoc) gl.uniform1i(maskTexLoc, 1);

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.bindVertexArray(null);
    } finally {
      renderer.resources.releaseRenderTarget(maskRT);
      renderer.bindRenderTarget(prevTarget);
    }
  }

  private renderGradientFill(
    grad: GradientLike,
    shapeW: number,
    shapeH: number,
    pad: number,
    worldMatrix: TMat2D,
    opacity: number,
    drawMask: (maskMatrix: TMat2D) => void,
  ): void {
    const localW = Math.max(1, shapeW + pad);
    const localH = Math.max(1, shapeH + pad);
    const renderer = this.renderer;
    const gl = renderer.gl;
    const fboW = Math.max(1, Math.round(localW * renderer.dpr));
    const fboH = Math.max(1, Math.round(localH * renderer.dpr));

    const prevTarget = renderer.activeRenderTarget;
    const maskRT = renderer.resources.acquireRenderTarget(fboW, fboH);

    try {
      renderer.bindRenderTarget(maskRT);
      renderer.clear(0, 0, 0, 0);
      drawMask([1, 0, 0, 1, localW * 0.5, localH * 0.5]);

      renderer.bindRenderTarget(prevTarget);
      const rampTex = this.getOrCreateGradientRamp(grad);
      const compiled = renderer.resources.getProgram(
        GRADIENT_VERTEX_SHADER,
        GRADIENT_FRAGMENT_SHADER,
      );

      const isPct = grad.gradientUnits === 'percentage';
      const ux = isPct ? Math.max(1e-6, shapeW) : 1;
      const uy = isPct ? Math.max(1e-6, shapeH) : 1;
      const ox = (grad.offsetX ?? 0) - shapeW * 0.5;
      const oy = (grad.offsetY ?? 0) - shapeH * 0.5;
      const m = grad.gradientTransform;
      const gradMat: TMat2D = m
        ? [
            ux * m[0],
            uy * m[1],
            ux * m[2],
            uy * m[3],
            ox + ux * m[4],
            oy + uy * m[5],
          ]
        : [ux, 0, 0, uy, ox, oy];
      const invGrad = invertTransform(gradMat);

      gl.useProgram(compiled.program);
      gl.bindVertexArray(renderer.resources.unitQuadVAO);
      mat2dToMat3(worldMatrix, this.transformMat3);
      mat2dToMat3(invGrad, this.gradTransformMat3);

      const locs = compiled.uniformLocations;
      const projLoc = locs.get('u_projection');
      const transformLoc = locs.get('u_transform');
      const sizeLoc = locs.get('u_size');
      const typeLoc = locs.get('u_gradientType');
      const p0Loc = locs.get('u_p0');
      const p1Loc = locs.get('u_p1');
      const radiiLoc = locs.get('u_radii');
      const invLoc = locs.get('u_invGradTransform');
      const opLoc = locs.get('u_opacity');
      const maskLoc = locs.get('u_mask');
      const rampLoc = locs.get('u_ramp');

      const c = grad.coords;
      if (projLoc) gl.uniformMatrix3fv(projLoc, false, renderer.projection);
      if (transformLoc)
        gl.uniformMatrix3fv(transformLoc, false, this.transformMat3);
      if (sizeLoc) gl.uniform2f(sizeLoc, localW, localH);
      if (typeLoc) gl.uniform1i(typeLoc, grad.type === 'radial' ? 1 : 0);
      if (p0Loc) gl.uniform2f(p0Loc, c.x1 ?? 0, c.y1 ?? 0);
      if (p1Loc) gl.uniform2f(p1Loc, c.x2 ?? (isPct ? 1 : shapeW), c.y2 ?? 0);
      if (radiiLoc) gl.uniform2f(radiiLoc, c.r1 ?? 0, c.r2 ?? 0);
      if (invLoc) gl.uniformMatrix3fv(invLoc, false, this.gradTransformMat3);
      if (opLoc) gl.uniform1f(opLoc, opacity);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, maskRT.texture);
      if (maskLoc) gl.uniform1i(maskLoc, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, rampTex);
      if (rampLoc) gl.uniform1i(rampLoc, 1);

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.bindVertexArray(null);
    } finally {
      renderer.resources.releaseRenderTarget(maskRT);
      renderer.bindRenderTarget(prevTarget);
    }
  }

  dispose(): void {
    this.textCache.dispose();
    this.overlayRenderer.dispose();
    const gl = this.renderer.gl;
    for (const target of this.ownedGroupTargets) {
      this.renderer.resources.releaseRenderTarget(target);
    }
    this.ownedGroupTargets.clear();
    this.groupCaches = new WeakMap();
    this.pathGeometryCache = new WeakMap();
    for (const tex of this.ownedRampTextures) {
      gl.deleteTexture(tex);
    }
    this.ownedRampTextures.clear();
    this.gradientRamps = new WeakMap();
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

interface FlattenedSubpath {
  points: Point2D[];
  closed: boolean;
}

function flattenPathCommands(
  commands: readonly (string | number)[][],
  offsetX: number,
  offsetY: number,
  curveSegments = 12,
): FlattenedSubpath[] {
  const subpaths: FlattenedSubpath[] = [];
  let current: FlattenedSubpath | null = null;
  let cx = 0;
  let cy = 0;

  for (const cmd of commands) {
    const op = cmd[0];
    if (op === 'M') {
      cx = Number(cmd[1]);
      cy = Number(cmd[2]);
      current = {
        points: [{ x: cx - offsetX, y: cy - offsetY }],
        closed: false,
      };
      subpaths.push(current);
    } else if (op === 'L' && current) {
      cx = Number(cmd[1]);
      cy = Number(cmd[2]);
      current.points.push({ x: cx - offsetX, y: cy - offsetY });
    } else if (op === 'H' && current) {
      cx = Number(cmd[1]);
      current.points.push({ x: cx - offsetX, y: cy - offsetY });
    } else if (op === 'V' && current) {
      cy = Number(cmd[1]);
      current.points.push({ x: cx - offsetX, y: cy - offsetY });
    } else if (op === 'Q' && current) {
      const x1 = Number(cmd[1]);
      const y1 = Number(cmd[2]);
      const x2 = Number(cmd[3]);
      const y2 = Number(cmd[4]);
      for (let i = 1; i <= curveSegments; i++) {
        const t = i / curveSegments;
        const mt = 1 - t;
        const x = mt * mt * cx + 2 * mt * t * x1 + t * t * x2;
        const y = mt * mt * cy + 2 * mt * t * y1 + t * t * y2;
        current.points.push({ x: x - offsetX, y: y - offsetY });
      }
      cx = x2;
      cy = y2;
    } else if (op === 'C' && current) {
      const x1 = Number(cmd[1]);
      const y1 = Number(cmd[2]);
      const x2 = Number(cmd[3]);
      const y2 = Number(cmd[4]);
      const x3 = Number(cmd[5]);
      const y3 = Number(cmd[6]);
      for (let i = 1; i <= curveSegments; i++) {
        const t = i / curveSegments;
        const mt = 1 - t;
        const x =
          mt * mt * mt * cx +
          3 * mt * mt * t * x1 +
          3 * mt * t * t * x2 +
          t * t * t * x3;
        const y =
          mt * mt * mt * cy +
          3 * mt * mt * t * y1 +
          3 * mt * t * t * y2 +
          t * t * t * y3;
        current.points.push({ x: x - offsetX, y: y - offsetY });
      }
      cx = x3;
      cy = y3;
    } else if ((op === 'Z' || op === 'z') && current) {
      current.closed = true;
    }
  }

  return subpaths;
}
