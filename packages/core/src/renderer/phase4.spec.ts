import { describe, expect, it } from 'vitest';
import {
  buildBrushStrokeMesh,
  buildDashedSegments,
  buildTextCacheKey,
  computeCursorRect,
  computeSelectionBoxRect,
  computeSelectionRects,
  decodeRGBToObjectId,
  encodeObjectIdToNormalizedRGBA,
  encodeObjectIdToRGB,
  getTextRasterPadding,
  logicalToGLPixelCoord,
  MAX_PICKABLE_OBJECT_ID,
  smoothBrushPoints,
  type TextLikeObject,
} from './index';

describe('textRenderer helpers', () => {
  const makeTextStub = (
    overrides: Partial<TextLikeObject> = {},
  ): TextLikeObject =>
    ({
      text: 'Hello\nWorld',
      fontSize: 20,
      fontFamily: 'Arial',
      lineHeight: 1.2,
      width: 100,
      height: 48,
      _textLines: [
        ['H', 'e', 'l', 'l', 'o'],
        ['W', 'o', 'r', 'l', 'd'],
      ],
      __charBounds: [
        [
          { left: 0, width: 10, kernedWidth: 10 },
          { left: 10, width: 10, kernedWidth: 10 },
          { left: 20, width: 10, kernedWidth: 10 },
          { left: 30, width: 10, kernedWidth: 10 },
          { left: 40, width: 10, kernedWidth: 10 },
        ],
        [
          { left: 0, width: 12, kernedWidth: 12 },
          { left: 12, width: 10, kernedWidth: 10 },
          { left: 22, width: 10, kernedWidth: 10 },
          { left: 32, width: 10, kernedWidth: 10 },
          { left: 42, width: 10, kernedWidth: 10 },
        ],
      ],
      getLineWidth: (idx: number) => (idx === 0 ? 50 : 52),
      getHeightOfLine: () => 24,
      _getLeftOffset: () => -50,
      _getLineLeftOffset: () => 25,
      _getTopOffset: () => -24,
      ...overrides,
    }) as TextLikeObject;

  it('builds distinct cache keys when text, style, or dpr change', () => {
    const base = makeTextStub();
    const k1 = buildTextCacheKey(base, 1);
    const k2 = buildTextCacheKey(base, 2);
    const k3 = buildTextCacheKey(makeTextStub({ text: 'Changed' }), 1);
    expect(k1).not.toBe(k2);
    expect(k1).not.toBe(k3);
    expect(
      getTextRasterPadding(makeTextStub({ stroke: '#000', strokeWidth: 6 })),
    ).toBe(7);
  });

  it('computes cursor and multi-line selection overlay rects', () => {
    const caret = computeCursorRect(
      makeTextStub({ selectionStart: 2, cursorWidth: 2 }),
    );
    expect(caret).toEqual({ x: -6, y: -24, width: 2, height: 24 });

    const sel = computeSelectionRects(
      makeTextStub({ selectionStart: 3, selectionEnd: 8 }),
    );
    expect(sel).toEqual([
      { x: 5, y: -24, width: 20, height: 24 },
      { x: -25, y: 0, width: 22, height: 24 },
    ]);
  });
});

describe('hitTest helpers', () => {
  it('round-trips 24-bit object IDs through RGB encoding', () => {
    for (const id of [0, 1, 255, 256, 65535, 123456, MAX_PICKABLE_OBJECT_ID]) {
      const [r, g, b] = encodeObjectIdToRGB(id);
      expect(decodeRGBToObjectId(r, g, b)).toBe(id);
    }
    const [nr, ng, nb, na] = encodeObjectIdToNormalizedRGBA(255);
    expect(nr).toBe(0);
    expect(ng).toBe(0);
    expect(nb).toBe(1);
    expect(na).toBe(1);
  });

  it('flips logical Y into WebGL bottom-up pixel coordinates', () => {
    expect(logicalToGLPixelCoord(10, 20, 2, 200)).toEqual({ px: 20, py: 159 });
  });
});

describe('overlayRenderer helpers', () => {
  it('normalizes selection marquee rects from arbitrary corners', () => {
    expect(computeSelectionBoxRect(120, 90, 20, 30)).toEqual({
      x: 20,
      y: 30,
      width: 100,
      height: 60,
    });
  });

  it('splits segments according to dashArray', () => {
    const dashes = buildDashedSegments(
      { x: 0, y: 0 },
      { x: 25, y: 0 },
      [10, 5],
    );
    expect(dashes).toHaveLength(2);
    expect(dashes[0]).toEqual([
      { x: 0, y: 0 },
      { x: 10, y: 0 },
    ]);
    expect(dashes[1]).toEqual([
      { x: 15, y: 0 },
      { x: 25, y: 0 },
    ]);
  });
});

describe('brushRenderer helpers', () => {
  it('smooths raw pointer samples and builds non-empty triangle meshes', () => {
    const raw = [
      { x: 0, y: 0 },
      { x: 0.1, y: 0.1 }, // decimated
      { x: 10, y: 0 },
      { x: 20, y: 10 },
    ];
    const smoothed = smoothBrushPoints(raw, 0.4, 4);
    expect(smoothed.length).toBeGreaterThan(raw.length);
    expect(smoothed[0]).toEqual({ x: 0, y: 0 });
    expect(smoothed[smoothed.length - 1]).toEqual({ x: 20, y: 10 });

    const mesh = buildBrushStrokeMesh(raw, 4);
    expect(mesh.length).toBeGreaterThan(0);
    expect(mesh.length % 6).toBe(0);
    expect(buildBrushStrokeMesh([{ x: 0, y: 0 }], 4).length).toBe(0);
  });
});
