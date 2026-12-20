import { describe, expect, it } from 'vitest';
import { parseColorToPremultipliedRGBA, parseColorToRGBA } from './colorUtils';
import {
  createBrightnessShader,
  createGrayscaleShader,
  createInvertShader,
  upgradeLegacyFilterShader,
} from './filterBridge';
import { extrudePolyline, triangulatePolygon } from './triangulate';

describe('colorUtils', () => {
  it('parses CSS colors to normalized RGBA and premultiplied RGBA', () => {
    const rgba = parseColorToRGBA('rgba(255, 0, 128, 0.5)');
    expect(rgba).not.toBeNull();
    expect(rgba![0]).toBeCloseTo(1);
    expect(rgba![1]).toBeCloseTo(0);
    expect(rgba![2]).toBeCloseTo(128 / 255);
    expect(rgba![3]).toBeCloseTo(0.5);

    const premul = parseColorToPremultipliedRGBA('rgba(255, 0, 0, 0.5)');
    expect(premul[0]).toBeCloseTo(0.5);
    expect(premul[1]).toBeCloseTo(0);
    expect(premul[2]).toBeCloseTo(0);
    expect(premul[3]).toBeCloseTo(0.5);

    expect(parseColorToRGBA('')).toBeNull();
    expect(parseColorToPremultipliedRGBA('transparent')).toEqual([0, 0, 0, 0]);
  });
});

describe('triangulate', () => {
  it('triangulates a square into 2 triangles (12 floats)', () => {
    const tris = triangulatePolygon([
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ]);
    expect(tris.length).toBe(12);
  });

  it('handles degenerate polygons cleanly', () => {
    expect(triangulatePolygon([{ x: 0, y: 0 }]).length).toBe(0);
    expect(extrudePolyline([{ x: 0, y: 0 }], 4).length).toBe(0);
  });

  it('extrudes open and closed polylines into triangle quads', () => {
    const pts = [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
    ];
    // 2 open segments -> 4 triangles -> 24 floats
    expect(extrudePolyline(pts, 2, false).length).toBe(24);
    // 3 closed segments -> 6 triangles -> 36 floats
    expect(extrudePolyline(pts, 2, true).length).toBe(36);
    // With round caps and joins, extra fan triangles are emitted
    expect(
      extrudePolyline(pts, 30, false, { lineCap: 'round', lineJoin: 'round' })
        .length,
    ).toBeGreaterThan(24);
    // Square caps add 2 quads (4 triangles = 24 floats); bevel join adds 1 triangle (6 floats)
    expect(
      extrudePolyline(pts, 4, false, { lineCap: 'square', lineJoin: 'bevel' })
        .length,
    ).toBe(24 + 24 + 6);
    // Miter join within limit adds 2 triangles (12 floats)
    expect(
      extrudePolyline(pts, 4, false, { lineJoin: 'miter', miterLimit: 4 })
        .length,
    ).toBe(24 + 12);
  });
});

describe('filterBridge', () => {
  it('upgrades legacy GLSL ES 1.00 filter shaders to ES 3.00', () => {
    const upgraded = upgradeLegacyFilterShader(`
      precision highp float;
      uniform sampler2D uTexture;
      varying vec2 vTexCoord;
      void main() {
        vec4 color = texture2D(uTexture, vTexCoord);
        gl_FragColor = color;
      }
    `);
    expect(upgraded).toContain('#version 300 es');
    expect(upgraded).toContain('in vec2 v_texCoord;');
    expect(upgraded).toContain('uniform sampler2D u_texture;');
    expect(upgraded).toContain('out vec4 outColor;');
    expect(upgraded).toContain('_unpremul(texture(u_texture, v_texCoord))');
    expect(upgraded).toContain('outColor = _premul(color);');
  });

  it('creates typed ShaderEffect instances for built-in filters', () => {
    const invert = createInvertShader(true, false);
    expect(invert.id).toBe('invert');
    expect(invert.fragmentSource).toContain('#version 300 es');

    const brightness = createBrightnessShader(0.25);
    expect(brightness.uniforms.uBrightness).toBe(0.25);

    const gray = createGrayscaleShader('luminosity');
    expect(gray.id).toBe('grayscale:luminosity');
  });
});
