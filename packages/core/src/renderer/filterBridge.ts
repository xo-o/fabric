import { fragmentSource as brightnessFrag } from '../filters/shaders/brightness';
import { fragmentSource as contrastFrag } from '../filters/shaders/constrast';
import { fragmentSource as grayscaleFrag } from '../filters/shaders/grayscale';
import { fragmentSource as invertFrag } from '../filters/shaders/invert';
import { fragmentSource as saturationFrag } from '../filters/shaders/saturation';
import { fragmentSource as vibranceFrag } from '../filters/shaders/vibrance';
import type { TGrayscaleMode } from '../filters/Grayscale';
import { ShaderEffect } from './ShaderEffect';
import type { ShaderEffectOptions, ShaderUniformMap } from './types';

/**
 * Upgrades a legacy GLSL ES 1.00 Fabric filter fragment shader into a
 * GLSL ES 3.00 fragment shader compatible with `WebGLRenderer`'s ping-pong pipeline.
 *
 * Handles:
 * - `#version 300 es` header and `out vec4 outColor;`
 * - `varying` -> `in`, `texture2D` -> `texture`, `gl_FragColor` -> `outColor`
 * - `uTexture` -> `u_texture`, `vTexCoord` -> `v_texCoord`
 * - Unpremultiplying RGB before filter math and re-premultiplying on output
 */
export function upgradeLegacyFilterShader(fragmentSource100: string): string {
  let body = fragmentSource100
    .replace(/precision\s+\w+\s+float\s*;/g, '')
    .replace(/\bvarying\s+vec2\s+vTexCoord\s*;/g, '')
    .replace(/\buniform\s+sampler2D\s+uTexture\s*;/g, '')
    .replace(
      /\btexture2D\s*\(\s*uTexture\s*,\s*vTexCoord\s*\)/g,
      '_unpremul(texture(u_texture, v_texCoord))',
    )
    .replace(/\btexture2D\s*\(/g, 'texture(')
    .replace(/\buTexture\b/g, 'u_texture')
    .replace(/\bvTexCoord\b/g, 'v_texCoord')
    .replace(/\bgl_FragColor\s*=\s*([^;]+);/g, (_match, expr: string) => {
      return `outColor = _premul(${expr});`;
    });

  // Remove any remaining `varying` declarations if a shader has extras.
  body = body.replace(/\bvarying\b/g, 'in');

  return /* glsl */ `#version 300 es
precision highp float;

in vec2 v_texCoord;
uniform sampler2D u_texture;
uniform float u_opacity;
out vec4 outColor;

vec4 _unpremul(vec4 c) {
  return c.a > 0.0001 ? vec4(c.rgb / c.a, c.a) : vec4(0.0);
}

vec4 _premul(vec4 c) {
  vec4 clamped = clamp(c, 0.0, 1.0);
  return vec4(clamped.rgb * clamped.a, clamped.a) * u_opacity;
}

${body}
`;
}

/**
 * Wraps a legacy Fabric GLSL ES 1.00 filter shader as a WebGL2 `ShaderEffect`.
 */
export function createFilterShaderEffect(
  id: string,
  fragmentSource100: string,
  uniforms: ShaderUniformMap = {},
  options: Omit<ShaderEffectOptions, 'id' | 'fragmentSource' | 'uniforms'> = {},
): ShaderEffect {
  return new ShaderEffect({
    id,
    fragmentSource: upgradeLegacyFilterShader(fragmentSource100),
    uniforms,
    ...options,
  });
}

export function createInvertShader(invert = true, alpha = false): ShaderEffect {
  return createFilterShaderEffect('invert', invertFrag, {
    uInvert: new Int32Array([invert ? 1 : 0]),
    uAlpha: new Int32Array([alpha ? 1 : 0]),
  });
}

export function createBrightnessShader(brightness = 0): ShaderEffect {
  return createFilterShaderEffect('brightness', brightnessFrag, {
    uBrightness: brightness,
  });
}

export function createContrastShader(contrast = 0): ShaderEffect {
  return createFilterShaderEffect('contrast', contrastFrag, {
    uContrast: contrast,
  });
}

export function createSaturationShader(saturation = 0): ShaderEffect {
  return createFilterShaderEffect('saturation', saturationFrag, {
    uSaturation: saturation,
  });
}

export function createVibranceShader(vibrance = 0): ShaderEffect {
  return createFilterShaderEffect('vibrance', vibranceFrag, {
    uVibrance: vibrance,
  });
}

export function createGrayscaleShader(
  mode: TGrayscaleMode = 'average',
): ShaderEffect {
  return createFilterShaderEffect(`grayscale:${mode}`, grayscaleFrag[mode]);
}
