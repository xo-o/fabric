import { describe, expect, it, vi } from 'vitest';
import { applyCompositeOperation, getSeparableBlendModeId } from './blending';
import {
  createGaussianBlurEffects,
  createShadowTintEffect,
  getPatternRepeatModeId,
  packGradientStops,
} from './effects';
import { MAX_GRADIENT_STOPS } from './shaders/effects';

describe('blending', () => {
  it('maps standard Porter-Duff composite operations to WebGL2 blend funcs', () => {
    const gl = {
      BLEND: 1,
      FUNC_ADD: 2,
      ONE: 3,
      ZERO: 4,
      SRC_ALPHA: 5,
      ONE_MINUS_SRC_ALPHA: 6,
      DST_ALPHA: 7,
      ONE_MINUS_DST_ALPHA: 8,
      enable: vi.fn(),
      blendEquation: vi.fn(),
      blendFunc: vi.fn(),
    } as unknown as WebGL2RenderingContext;

    expect(applyCompositeOperation(gl, 'source-over')).toBe(true);
    expect(gl.blendFunc).toHaveBeenLastCalledWith(
      gl.ONE,
      gl.ONE_MINUS_SRC_ALPHA,
    );

    expect(applyCompositeOperation(gl, 'destination-in')).toBe(true);
    expect(gl.blendFunc).toHaveBeenLastCalledWith(gl.ZERO, gl.SRC_ALPHA);

    expect(applyCompositeOperation(gl, 'lighter')).toBe(true);
    expect(gl.blendFunc).toHaveBeenLastCalledWith(gl.ONE, gl.ONE);

    expect(applyCompositeOperation(gl, 'multiply')).toBe(false);
    expect(getSeparableBlendModeId('multiply')).toBe(1);
    expect(getSeparableBlendModeId('screen')).toBe(2);
    expect(getSeparableBlendModeId('overlay')).toBe(3);
  });
});

describe('effects helpers', () => {
  it('sorts and packs gradient stops into fixed-size typed arrays', () => {
    const packed = packGradientStops([
      { offset: 1, color: 'rgba(0, 0, 255, 1)' },
      { offset: 0, color: 'rgba(255, 0, 0, 0.5)' },
    ]);
    expect(packed.stopCount).toBe(2);
    expect(packed.offsets.length).toBe(MAX_GRADIENT_STOPS);
    expect(packed.colors.length).toBe(MAX_GRADIENT_STOPS * 4);
    expect(packed.offsets[0]).toBe(0);
    expect(packed.offsets[1]).toBe(1);
    expect(packed.colors[0]).toBeCloseTo(1);
    expect(packed.colors[3]).toBeCloseTo(0.5);
    expect(packed.colors[6]).toBeCloseTo(1);
  });

  it('maps pattern repeat modes and builds blur/shadow effects', () => {
    expect(getPatternRepeatModeId('repeat')).toBe(0);
    expect(getPatternRepeatModeId('repeat-x')).toBe(1);
    expect(getPatternRepeatModeId('repeat-y')).toBe(2);
    expect(getPatternRepeatModeId('no-repeat')).toBe(3);

    const blurs = createGaussianBlurEffects(6);
    expect(blurs).toHaveLength(2);
    expect(blurs[0].uniforms.u_direction).toEqual([1, 0]);
    expect(blurs[1].uniforms.u_direction).toEqual([0, 1]);
    expect(blurs[0].padding).toBe(12);

    const tint = createShadowTintEffect('rgba(0, 0, 0, 0.5)');
    expect(tint.id).toBe('shadow:tint');
    expect(tint.uniforms.u_shadowColor).toEqual([0, 0, 0, 0.5]);
  });
});
