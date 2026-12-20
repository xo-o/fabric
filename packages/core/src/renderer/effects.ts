import { parseColorToRGBA, parseColorToPremultipliedRGBA } from './colorUtils';
import { ShaderEffect } from './ShaderEffect';
import {
  GAUSSIAN_BLUR_FRAGMENT_SHADER,
  MASK_COMPOSITE_FRAGMENT_SHADER,
  MAX_GRADIENT_STOPS,
  SHADOW_TINT_FRAGMENT_SHADER,
} from './shaders/effects';

export interface GradientStopInput {
  offset: number;
  color: string;
}

export interface PackedGradientStops {
  stopCount: number;
  offsets: Float32Array;
  colors: Float32Array;
}

/**
 * Packs gradient color stops into fixed-size typed arrays matching
 * `GRADIENT_FRAGMENT_SHADER` (`MAX_GRADIENT_STOPS = 16`).
 */
export function packGradientStops(
  stops: readonly GradientStopInput[],
): PackedGradientStops {
  const sorted = [...stops]
    .sort((a, b) => a.offset - b.offset)
    .slice(0, MAX_GRADIENT_STOPS);

  const offsets = new Float32Array(MAX_GRADIENT_STOPS);
  const colors = new Float32Array(MAX_GRADIENT_STOPS * 4);

  for (let i = 0; i < sorted.length; i++) {
    offsets[i] = sorted[i].offset;
    const rgba = parseColorToRGBA(sorted[i].color) ?? [0, 0, 0, 0];
    colors[i * 4] = rgba[0];
    colors[i * 4 + 1] = rgba[1];
    colors[i * 4 + 2] = rgba[2];
    colors[i * 4 + 3] = rgba[3];
  }

  return { stopCount: sorted.length, offsets, colors };
}

export type PatternRepeatString =
  | 'repeat'
  | 'repeat-x'
  | 'repeat-y'
  | 'no-repeat'
  | ''
  | null
  | undefined;

export function getPatternRepeatModeId(repeat: PatternRepeatString): number {
  switch (repeat) {
    case 'repeat-x':
      return 1;
    case 'repeat-y':
      return 2;
    case 'no-repeat':
      return 3;
    default:
      return 0;
  }
}

export function createMaskCompositeEffect(
  maskTexture: WebGLTexture,
  inverted = false,
): ShaderEffect {
  return new ShaderEffect({
    id: inverted ? 'mask:inverted' : 'mask:normal',
    fragmentSource: MASK_COMPOSITE_FRAGMENT_SHADER,
    uniforms: {
      u_maskTexture: maskTexture,
      u_inverted: new Int32Array([inverted ? 1 : 0]),
    },
  });
}

export function createGaussianBlurEffects(radius: number): ShaderEffect[] {
  const padding = Math.ceil(Math.max(0, radius) * 2);
  return [
    new ShaderEffect({
      id: 'blur:horizontal',
      fragmentSource: GAUSSIAN_BLUR_FRAGMENT_SHADER,
      uniforms: {
        u_direction: [1, 0],
        u_radius: radius,
      },
      padding,
    }),
    new ShaderEffect({
      id: 'blur:vertical',
      fragmentSource: GAUSSIAN_BLUR_FRAGMENT_SHADER,
      uniforms: {
        u_direction: [0, 1],
        u_radius: radius,
      },
      padding,
    }),
  ];
}

export function createShadowTintEffect(
  color: string,
  opacity = 1,
): ShaderEffect {
  const premul = parseColorToPremultipliedRGBA(color, opacity);
  return new ShaderEffect({
    id: 'shadow:tint',
    fragmentSource: SHADOW_TINT_FRAGMENT_SHADER,
    uniforms: {
      u_shadowColor: premul,
    },
  });
}
