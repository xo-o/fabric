import type { ShaderEffectOptions, ShaderUniformMap } from './types';

/**
 * Default GLSL ES 3.00 vertex shader for fullscreen quad / FBO shader passes.
 * Outputs `v_texCoord` with standard WebGL orientation `(0, 0)` bottom-left to `(1, 1)` top-left.
 */
export const DEFAULT_PASS_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 a_position;
in vec2 a_texCoord;

out vec2 v_texCoord;

void main() {
  v_texCoord = a_texCoord;
  gl_Position = vec4(a_position, 0.0, 1.0);
}
`;

/**
 * Default GLSL ES 3.00 fragment shader (pass-through with opacity multiplier).
 */
export const DEFAULT_PASS_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_texCoord;
uniform sampler2D u_texture;
uniform float u_opacity;

out vec4 outColor;

void main() {
  outColor = texture(u_texture, v_texCoord) * u_opacity;
}
`;

/**
 * Vertex shader for drawing a textured quad transformed in Fabric's Y-down pixel space.
 */
export const DEFAULT_QUAD_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 a_position;
in vec2 a_texCoord;

uniform mat3 u_projection;
uniform mat3 u_transform;
uniform vec2 u_size;

out vec2 v_texCoord;

void main() {
  vec2 localPos = a_position * u_size;
  vec3 clip = u_projection * u_transform * vec3(localPos, 1.0);
  v_texCoord = a_texCoord;
  gl_Position = vec4(clip.xy, 0.0, 1.0);
}
`;

/**
 * Represents a WebGL2 shader effect that can be attached to an individual
 * `FabricObject` (`object.shaders`) or globally to a `StaticCanvas` (`canvas.shaders`).
 */
export class ShaderEffect {
  id?: string;
  vertexSource: string;
  fragmentSource: string;
  uniforms: ShaderUniformMap;
  passes: number;
  padding: number;
  enabled: boolean;

  constructor(options: ShaderEffectOptions) {
    this.id = options.id;
    this.vertexSource = options.vertexSource ?? DEFAULT_PASS_VERTEX_SHADER;
    this.fragmentSource = options.fragmentSource;
    this.uniforms = { ...(options.uniforms ?? {}) };
    this.passes = options.passes ?? 1;
    this.padding = options.padding ?? 0;
    this.enabled = options.enabled ?? true;
  }

  get cacheKey(): string {
    return `${this.vertexSource}\0${this.fragmentSource}`;
  }

  setUniform(name: string, value: ShaderUniformMap[string]): void {
    this.uniforms[name] = value;
  }

  clone(): ShaderEffect {
    return new ShaderEffect({
      id: this.id,
      vertexSource: this.vertexSource,
      fragmentSource: this.fragmentSource,
      uniforms: { ...this.uniforms },
      passes: this.passes,
      padding: this.padding,
      enabled: this.enabled,
    });
  }
}
