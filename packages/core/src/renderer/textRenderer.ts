import { createCanvasElement } from '../util/misc/dom';
import type { FabricObject as BaseFabricObject } from '../shapes/Object/Object';

export interface TextLikeObject extends BaseFabricObject {
  text?: string;
  fontSize?: number;
  fontFamily?: string;
  fontWeight?: string | number;
  fontStyle?: string;
  textAlign?: string;
  lineHeight?: number;
  charSpacing?: number;
  underline?: boolean;
  overline?: boolean;
  linethrough?: boolean;
  textBackgroundColor?: string;
  direction?: string;
  styles?: Record<string, unknown>;
  isEditing?: boolean;
  selectionStart?: number;
  selectionEnd?: number;
  selectionColor?: string;
  cursorWidth?: number;
  cursorColor?: string;
  _textLines?: string[][];
  _forceClearCache?: boolean;
  initDimensions?: () => void;
  _setTextStyles?: (ctx: CanvasRenderingContext2D) => void;
  _renderText?: (ctx: CanvasRenderingContext2D) => void;
  _renderTextLinesBackground?: (ctx: CanvasRenderingContext2D) => void;
  _renderTextCommon?: (
    ctx: CanvasRenderingContext2D,
    method: 'fillText' | 'strokeText',
  ) => void;
  _renderTextDecoration?: (
    ctx: CanvasRenderingContext2D,
    type: 'underline' | 'overline' | 'linethrough',
  ) => void;
  _getLeftOffset?: () => number;
  _getTopOffset?: () => number;
  _getLineLeftOffset?: (lineIndex: number) => number;
  getHeightOfLine?: (lineIndex: number) => number;
  getLineWidth?: (lineIndex: number) => number;
  __charBounds?: { left: number; width: number; kernedWidth: number }[][];
}

export interface TextOverlayRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface CachedTextEntry {
  cacheKey: string;
  canvas: HTMLCanvasElement;
  logicalWidth: number;
  logicalHeight: number;
  dpr: number;
  texture: WebGLTexture | null;
}

/**
 * Computes a deterministic cache key for a Fabric text object so we only
 * re-rasterize when text content, styling, dimensions, or DPR change.
 */
export function buildTextCacheKey(obj: TextLikeObject, dpr: number): string {
  const parts = [
    obj.text ?? '',
    obj.fontSize ?? 40,
    obj.fontFamily ?? 'Times New Roman',
    obj.fontWeight ?? 'normal',
    obj.fontStyle ?? 'normal',
    obj.textAlign ?? 'left',
    obj.lineHeight ?? 1.16,
    obj.charSpacing ?? 0,
    obj.underline ? 'u' : '',
    obj.overline ? 'o' : '',
    obj.linethrough ? 'l' : '',
    obj.fill ?? '',
    obj.stroke ?? '',
    obj.strokeWidth ?? 0,
    obj.paintFirst ?? 'fill',
    obj.backgroundColor ?? '',
    obj.textBackgroundColor ?? '',
    obj.direction ?? 'ltr',
    obj.width ?? 0,
    obj.height ?? 0,
    dpr,
    obj.styles ? JSON.stringify(obj.styles) : '',
  ];
  return parts.join('\0');
}

/**
 * Computes the extra padding needed around a text object's rasterized canvas
 * so strokes, ascenders/descenders, and decorations are not clipped.
 */
export function getTextRasterPadding(obj: TextLikeObject): number {
  const strokePad = obj.stroke ? (obj.strokeWidth ?? 0) * 0.5 : 0;
  return Math.ceil(strokePad + 4);
}

/**
 * Computes a WebGL2 overlay rect (in object-local centered coordinates) for the
 * `IText` / `Textbox` blinking caret. Keeping the caret outside the text texture
 * makes blinking zero-cost on the GPU.
 */
export function computeCursorRect(obj: TextLikeObject): TextOverlayRect | null {
  const lines = obj._textLines;
  if (!lines || lines.length === 0) {
    return null;
  }
  const selStart = obj.selectionStart ?? 0;
  const { lineIndex, charIndex } = locateLineAndChar(lines, selStart);

  const lineBounds = obj.__charBounds?.[lineIndex];
  const leftOffset = obj._getLeftOffset?.() ?? -(obj.width ?? 0) * 0.5;
  const lineLeft = leftOffset + (obj._getLineLeftOffset?.(lineIndex) ?? 0);
  const topOffset = obj._getTopOffset?.() ?? -(obj.height ?? 0) * 0.5;

  let y = topOffset;
  for (let i = 0; i < lineIndex; i++) {
    y +=
      obj.getHeightOfLine?.(i) ??
      (obj.fontSize ?? 40) * (obj.lineHeight ?? 1.16);
  }
  const lineHeight =
    obj.getHeightOfLine?.(lineIndex) ??
    (obj.fontSize ?? 40) * (obj.lineHeight ?? 1.16);

  let x = lineLeft;
  if (lineBounds && charIndex > 0) {
    const prev = lineBounds[Math.min(charIndex - 1, lineBounds.length - 1)];
    if (prev) {
      x += prev.left + prev.kernedWidth;
    }
  }

  const width = Math.max(1, obj.cursorWidth ?? 2);
  return {
    x: x - width * 0.5,
    y,
    width,
    height: lineHeight,
  };
}

/**
 * Computes WebGL2 overlay rectangles (in object-local centered coordinates) for
 * the selected range of an `IText` / `Textbox` object.
 */
export function computeSelectionRects(obj: TextLikeObject): TextOverlayRect[] {
  const lines = obj._textLines;
  const start = obj.selectionStart ?? 0;
  const end = obj.selectionEnd ?? 0;
  if (!lines || lines.length === 0 || end <= start) {
    return [];
  }

  const startPos = locateLineAndChar(lines, start);
  const endPos = locateLineAndChar(lines, end);
  const topOffset = obj._getTopOffset?.() ?? -(obj.height ?? 0) * 0.5;

  const rects: TextOverlayRect[] = [];
  let y = topOffset;
  for (let lineIdx = 0; lineIdx < lines.length; lineIdx++) {
    const lineHeight =
      obj.getHeightOfLine?.(lineIdx) ??
      (obj.fontSize ?? 40) * (obj.lineHeight ?? 1.16);

    if (lineIdx >= startPos.lineIndex && lineIdx <= endPos.lineIndex) {
      const lineLen = lines[lineIdx].length;
      const fromChar = lineIdx === startPos.lineIndex ? startPos.charIndex : 0;
      const toChar = lineIdx === endPos.lineIndex ? endPos.charIndex : lineLen;

      if (toChar > fromChar) {
        const lineBounds = obj.__charBounds?.[lineIdx];
        const lineWidth = obj.getLineWidth?.(lineIdx) ?? 0;
        const leftOffset = obj._getLeftOffset?.() ?? -(obj.width ?? 0) * 0.5;
        const lineLeft = leftOffset + (obj._getLineLeftOffset?.(lineIdx) ?? 0);
        let x0 = lineLeft;
        let x1 = lineLeft + lineWidth;

        if (lineBounds && lineBounds.length > 0) {
          const first = lineBounds[fromChar];
          const last = lineBounds[Math.min(toChar - 1, lineBounds.length - 1)];
          if (first) {
            x0 = lineLeft + first.left;
          }
          if (last) {
            x1 = lineLeft + last.left + last.kernedWidth;
          }
        }

        if (x1 > x0) {
          rects.push({ x: x0, y, width: x1 - x0, height: lineHeight });
        }
      }
    }

    y += lineHeight;
  }

  return rects;
}

function locateLineAndChar(
  lines: readonly string[][],
  flatIndex: number,
): { lineIndex: number; charIndex: number } {
  let remaining = Math.max(0, flatIndex);
  for (let i = 0; i < lines.length; i++) {
    const len = lines[i].length;
    if (remaining <= len) {
      return { lineIndex: i, charIndex: remaining };
    }
    remaining -= len + 1;
  }
  const lastLine = Math.max(0, lines.length - 1);
  return { lineIndex: lastLine, charIndex: lines[lastLine]?.length ?? 0 };
}

/**
 * Caches rasterized text canvases keyed by `buildTextCacheKey` so static text
 * only re-uploads to the GPU when content or styling actually changes.
 */
export class TextTextureCache {
  private entries = new WeakMap<object, CachedTextEntry>();
  private gl: WebGL2RenderingContext;

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl;
  }

  getOrRasterize(
    obj: TextLikeObject,
    dpr: number,
    upload: (canvas: HTMLCanvasElement) => WebGLTexture,
  ): {
    texture: WebGLTexture;
    logicalWidth: number;
    logicalHeight: number;
  } | null {
    if (obj._forceClearCache && typeof obj.initDimensions === 'function') {
      obj.initDimensions();
    }
    const pad = getTextRasterPadding(obj);
    const logicalWidth = Math.max(1, (obj.width ?? 1) + pad * 2);
    const logicalHeight = Math.max(1, (obj.height ?? 1) + pad * 2);
    const key = buildTextCacheKey(obj, dpr);

    const existing = this.entries.get(obj);
    if (existing && existing.cacheKey === key && existing.texture) {
      return {
        texture: existing.texture,
        logicalWidth: existing.logicalWidth,
        logicalHeight: existing.logicalHeight,
      };
    }

    const canvas = existing?.canvas ?? createCanvasElement();
    const pixelW = Math.max(1, Math.round(logicalWidth * dpr));
    const pixelH = Math.max(1, Math.round(logicalHeight * dpr));
    if (canvas.width !== pixelW || canvas.height !== pixelH) {
      canvas.width = pixelW;
      canvas.height = pixelH;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return null;
    }

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, pixelW, pixelH);
    ctx.scale(dpr, dpr);
    ctx.translate(logicalWidth * 0.5, logicalHeight * 0.5);

    if (typeof obj._renderText === 'function') {
      obj._setTextStyles?.(ctx);
      obj._renderTextLinesBackground?.(ctx);
      obj._renderTextDecoration?.(ctx, 'underline');
      obj._renderText(ctx);
      obj._renderTextDecoration?.(ctx, 'overline');
      obj._renderTextDecoration?.(ctx, 'linethrough');
    } else if (typeof obj._renderTextCommon === 'function') {
      obj._setTextStyles?.(ctx);
      obj._renderTextLinesBackground?.(ctx);
      obj._renderTextDecoration?.(ctx, 'underline');
      if (obj.paintFirst === 'stroke') {
        obj._renderTextCommon(ctx, 'strokeText');
        obj._renderTextCommon(ctx, 'fillText');
      } else {
        obj._renderTextCommon(ctx, 'fillText');
        obj._renderTextCommon(ctx, 'strokeText');
      }
      obj._renderTextDecoration?.(ctx, 'overline');
      obj._renderTextDecoration?.(ctx, 'linethrough');
    }

    const texture = upload(canvas);
    this.entries.set(obj, {
      cacheKey: key,
      canvas,
      logicalWidth,
      logicalHeight,
      dpr,
      texture,
    });

    return { texture, logicalWidth, logicalHeight };
  }

  invalidate(obj: object): void {
    this.entries.delete(obj);
  }

  dispose(): void {
    // Textures are owned and freed by GLResourceManager.dispose().
    this.entries = new WeakMap();
    void this.gl;
  }
}
