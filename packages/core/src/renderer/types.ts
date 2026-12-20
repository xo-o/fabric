export type ShaderUniformValue =
  | number
  | boolean
  | readonly number[]
  | Float32Array
  | Int32Array
  | WebGLTexture;

export type ShaderUniformMap = Record<string, ShaderUniformValue>;

export interface ShaderEffectOptions {
  /**
   * Optional unique identifier for debugging or serialization.
   */
  id?: string;
  /**
   * GLSL ES 3.00 fragment shader source.
   * Built-in uniforms bound automatically when declared:
   * - `u_texture` (sampler2D)
   * - `u_resolution` (vec2)
   * - `u_time` (float)
   * - `u_opacity` (float)
   */
  fragmentSource: string;
  /**
   * Optional GLSL ES 3.00 vertex shader source.
   * Defaults to the standard fullscreen quad vertex shader.
   */
  vertexSource?: string;
  /**
   * Custom uniforms bound before each draw call.
   */
  uniforms?: ShaderUniformMap;
  /**
   * Number of times this shader pass is executed sequentially.
   * @default 1
   */
  passes?: number;
  /**
   * Extra pixel padding reserved around an object's bounds (e.g. for blur/glow).
   * @default 0
   */
  padding?: number;
  /**
   * Whether this shader effect is active during rendering.
   * @default true
   */
  enabled?: boolean;
}

export type GLTextureSource =
  | HTMLImageElement
  | HTMLCanvasElement
  | HTMLVideoElement
  | ImageBitmap
  | OffscreenCanvas;

export interface RenderTarget {
  framebuffer: WebGLFramebuffer;
  texture: WebGLTexture;
  width: number;
  height: number;
  /** @internal */
  inUse: boolean;
}

export interface CompiledProgram {
  program: WebGLProgram;
  uniformLocations: Map<string, WebGLUniformLocation | null>;
  attributeLocations: Map<string, number>;
}

export interface WebGLRendererOptions {
  alpha?: boolean;
  antialias?: boolean;
  stencil?: boolean;
  premultipliedAlpha?: boolean;
  preserveDrawingBuffer?: boolean;
  powerPreference?: WebGLPowerPreference;
  onContextLost?: (event: Event) => void;
  onContextRestored?: (event: Event) => void;
}
