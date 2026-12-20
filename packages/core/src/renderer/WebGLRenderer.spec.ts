import { describe, expect, it } from 'vitest';
import { createCanvasElement } from '../util/misc/dom';
import { createOrthoMat3, mat2dToMat3, multiplyMat3 } from './matrix';
import { BrushRenderer } from './brushRenderer';
import { HitTestPicker } from './hitTest';
import { OverlayRenderer } from './overlayRenderer';
import { SceneRenderer } from './SceneRenderer';
import { ShaderEffect } from './ShaderEffect';
import { WebGLRenderer } from './WebGLRenderer';
import type { FabricObject as BaseFabricObject } from '../shapes/Object/Object';

const INVERT_SHADER = /* glsl */ `#version 300 es
precision highp float;
in vec2 v_texCoord;
uniform sampler2D u_texture;
out vec4 outColor;
void main() {
  vec4 c = texture(u_texture, v_texCoord);
  outColor = vec4(vec3(c.a) - c.rgb, c.a);
}
`;

const TINT_SHADER = /* glsl */ `#version 300 es
precision highp float;
in vec2 v_texCoord;
uniform sampler2D u_texture;
uniform vec3 u_tint;
uniform float u_time;
out vec4 outColor;
void main() {
  vec4 c = texture(u_texture, v_texCoord);
  float pulse = step(0.0, u_time);
  outColor = vec4(c.rgb * u_tint * pulse, c.a);
}
`;

const hasWebGL2 = () => {
  const c = createCanvasElement();
  return Boolean(c.getContext('webgl2'));
};

function readPixel(
  gl: WebGL2RenderingContext,
  x: number,
  y: number,
): [number, number, number, number] {
  const data = new Uint8Array(4);
  gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, data);
  return [data[0], data[1], data[2], data[3]];
}

describe('renderer matrix helpers', () => {
  it('maps Fabric Y-down corners to WebGL NDC', () => {
    const ortho = createOrthoMat3(200, 100);
    // (0, 0) -> (-1, 1)
    expect(ortho[6]).toBeCloseTo(-1);
    expect(ortho[7]).toBeCloseTo(1);
    // (200, 100) -> (1, -1)
    expect(ortho[0] * 200 + ortho[6]).toBeCloseTo(1);
    expect(ortho[4] * 100 + ortho[7]).toBeCloseTo(-1);
  });

  it('converts TMat2D and multiplies mat3', () => {
    const id = mat2dToMat3([1, 0, 0, 1, 0, 0]);
    const t = mat2dToMat3([2, 0, 0, 3, 10, 20]);
    const res = multiplyMat3(id, t);
    expect(Array.from(res)).toEqual(Array.from(t));
  });
});

describe('WebGLRenderer', () => {
  it('throws when WebGL2 is unavailable (no fallback)', () => {
    const fakeCanvas = {
      width: 10,
      height: 10,
      getContext: () => null,
      addEventListener: () => {},
      removeEventListener: () => {},
    } as unknown as HTMLCanvasElement;

    expect(() => new WebGLRenderer(fakeCanvas)).toThrow(/WebGL2/);
  });

  it.skipIf(!hasWebGL2())(
    'draws a textured quad with consistent top-left orientation',
    () => {
      const target = createCanvasElement();
      const renderer = new WebGLRenderer(target, {
        preserveDrawingBuffer: true,
      });
      renderer.resize(20, 20, 1);

      const src = createCanvasElement();
      src.width = 20;
      src.height = 20;
      const ctx = src.getContext('2d')!;
      ctx.fillStyle = 'rgb(255, 0, 0)'; // top half red
      ctx.fillRect(0, 0, 20, 10);
      ctx.fillStyle = 'rgb(0, 0, 255)'; // bottom half blue
      ctx.fillRect(0, 10, 20, 10);

      renderer.clear(0, 0, 0, 0);
      renderer.drawTexturedQuad(src, 20, 20, [1, 0, 0, 1, 0, 0], 1);

      // gl.readPixels uses bottom-left origin: y=15 is top half, y=4 is bottom half.
      expect(readPixel(renderer.gl, 10, 15)).toEqual([255, 0, 0, 255]);
      expect(readPixel(renderer.gl, 10, 4)).toEqual([0, 0, 255, 255]);

      renderer.dispose();
    },
  );

  it.skipIf(!hasWebGL2())(
    'applies per-object shader chain (single and multi-pass ping-pong)',
    () => {
      const target = createCanvasElement();
      const renderer = new WebGLRenderer(target, {
        preserveDrawingBuffer: true,
      });
      renderer.resize(16, 16, 1);
      renderer.setFrameTime(1.0);

      const src = createCanvasElement();
      src.width = 16;
      src.height = 16;
      const ctx = src.getContext('2d')!;
      ctx.fillStyle = 'rgb(255, 0, 0)';
      ctx.fillRect(0, 0, 16, 16);

      const invert = new ShaderEffect({
        id: 'invert',
        fragmentSource: INVERT_SHADER,
      });
      const tint = new ShaderEffect({
        id: 'tint',
        fragmentSource: TINT_SHADER,
        uniforms: { u_tint: [0, 1, 0] },
      });

      // Red -> Invert -> Cyan (0, 255, 255) -> Tint(0, 1, 0) -> Green (0, 255, 0)
      renderer.clear(0, 0, 0, 0);
      renderer.drawTexturedQuad(src, 16, 16, [1, 0, 0, 1, 0, 0], 1, [
        invert,
        tint,
      ]);
      expect(readPixel(renderer.gl, 8, 8)).toEqual([0, 255, 0, 255]);

      // Disabled shader is skipped: Red -> Tint(0, 1, 0) -> Black (0, 0, 0)
      invert.enabled = false;
      renderer.clear(0, 0, 0, 0);
      renderer.drawTexturedQuad(src, 16, 16, [1, 0, 0, 1, 0, 0], 1, [
        invert,
        tint,
      ]);
      expect(readPixel(renderer.gl, 8, 8)).toEqual([0, 0, 0, 255]);

      // Double-invert returns original red
      invert.enabled = true;
      invert.passes = 2;
      renderer.clear(0, 0, 0, 0);
      renderer.drawTexturedQuad(src, 16, 16, [1, 0, 0, 1, 0, 0], 1, [invert]);
      expect(readPixel(renderer.gl, 8, 8)).toEqual([255, 0, 0, 255]);

      renderer.dispose();
    },
  );

  it.skipIf(!hasWebGL2())(
    'applies global scene shaders via renderWithGlobalShaders',
    () => {
      const target = createCanvasElement();
      const renderer = new WebGLRenderer(target, {
        preserveDrawingBuffer: true,
      });
      renderer.resize(16, 16, 1);

      const src = createCanvasElement();
      src.width = 16;
      src.height = 16;
      const ctx = src.getContext('2d')!;
      ctx.fillStyle = 'rgb(0, 255, 0)';
      ctx.fillRect(0, 0, 16, 16);

      const invert = new ShaderEffect({
        id: 'global-invert',
        fragmentSource: INVERT_SHADER,
      });

      renderer.renderWithGlobalShaders([invert], () => {
        renderer.drawTexturedQuad(src, 16, 16, [1, 0, 0, 1, 0, 0], 1);
      });

      // Green inverted -> Magenta (255, 0, 255)
      expect(readPixel(renderer.gl, 8, 8)).toEqual([255, 0, 255, 255]);

      renderer.dispose();
    },
  );

  it.skipIf(!hasWebGL2())(
    'renders SDF shapes and picks objects by RGB ID on WebGL2',
    () => {
      const target = createCanvasElement();
      const renderer = new WebGLRenderer(target, {
        preserveDrawingBuffer: true,
      });
      renderer.resize(40, 40, 1);

      const rectObj = {
        type: 'rect',
        visible: true,
        opacity: 1,
        width: 20,
        height: 20,
        rx: 0,
        ry: 0,
        fill: 'rgb(255, 0, 0)',
        stroke: '',
        strokeWidth: 0,
        paintFirst: 'fill',
        shaders: [],
        globalCompositeOperation: 'source-over',
        calcOwnMatrix: () => [1, 0, 0, 1, 15, 15] as const,
      } as unknown as BaseFabricObject;

      const scene = new SceneRenderer(renderer);
      renderer.clear(0, 0, 0, 0);
      scene.renderObject(rectObj);

      // Center of rect at logical (15, 15) -> WebGL y = 40 - 1 - 15 = 24
      expect(readPixel(renderer.gl, 15, 24)).toEqual([255, 0, 0, 255]);
      // Outside rect at logical (35, 35) -> transparent
      expect(readPixel(renderer.gl, 35, 4)).toEqual([0, 0, 0, 0]);

      const picker = new HitTestPicker(renderer);
      expect(picker.pickObject([rectObj], 15, 15)).toBe(rectObj);
      expect(picker.pickObject([rectObj], 35, 35)).toBeUndefined();

      picker.dispose();
      scene.dispose();
      renderer.dispose();
    },
  );

  it.skipIf(!hasWebGL2())(
    'renders selection marquee overlays and brush strokes on WebGL2',
    () => {
      const target = createCanvasElement();
      const renderer = new WebGLRenderer(target, {
        preserveDrawingBuffer: true,
      });
      renderer.resize(40, 40, 1);

      const overlay = new OverlayRenderer(renderer);
      renderer.clear(0, 0, 0, 0);
      overlay.renderSelectionBox(
        { x: 10, y: 10, width: 20, height: 20 },
        'rgb(0, 0, 255)',
        'rgb(255, 255, 255)',
        1,
      );
      expect(readPixel(renderer.gl, 20, 20)).toEqual([0, 0, 255, 255]);

      const brush = new BrushRenderer(renderer);
      renderer.clear(0, 0, 0, 0);
      brush.renderStroke(
        [
          { x: 5, y: 20 },
          { x: 20, y: 20 },
          { x: 35, y: 20 },
        ],
        { color: 'rgb(0, 255, 0)', width: 8 },
      );
      expect(readPixel(renderer.gl, 20, 19)).toEqual([0, 255, 0, 255]);

      brush.dispose();
      overlay.dispose();
      renderer.dispose();
    },
  );
});
