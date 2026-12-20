import { FabricError } from '../util/internals/console';
import type { CompiledProgram, GLTextureSource, RenderTarget } from './types';

/**
 * Owns WebGL2 GPU resources: compiled shader programs, shared quad VAOs/VBOs,
 * texture uploads/cache, and a reusable pool of framebuffers for ping-pong passes.
 */
export class GLResourceManager {
  readonly gl: WebGL2RenderingContext;

  private programs = new Map<string, CompiledProgram>();
  private textures = new WeakMap<object, WebGLTexture>();
  private ownedTextures = new Set<WebGLTexture>();
  private renderTargets: RenderTarget[] = [];

  fullscreenQuadVAO: WebGLVertexArrayObject | null = null;
  unitQuadVAO: WebGLVertexArrayObject | null = null;
  private quadBuffers: WebGLBuffer[] = [];

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl;
    this.initQuadGeometry();
  }

  private initQuadGeometry(): void {
    // Fullscreen quad in NDC (-1..1) with WebGL UV (0..1, bottom-left origin)
    const fullscreenData = new Float32Array([
      // x, y, u, v
      -1, -1, 0, 0, 1, -1, 1, 0, -1, 1, 0, 1, 1, 1, 1, 1,
    ]);
    this.fullscreenQuadVAO = this.createQuadVAO(fullscreenData);

    // Unit quad in Fabric Y-down local space (0..1).
    // External textures are uploaded with UNPACK_FLIP_Y_WEBGL=true so (0, 0) top-left maps to UV (0, 1).
    const unitData = new Float32Array([
      // x, y, u, v
      0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0,
    ]);
    this.unitQuadVAO = this.createQuadVAO(unitData);
  }

  private createQuadVAO(data: Float32Array): WebGLVertexArrayObject {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    const buffer = gl.createBuffer();
    if (!vao || !buffer) {
      throw new FabricError('Failed to allocate WebGL2 quad geometry.');
    }
    this.quadBuffers.push(buffer);

    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);

    const stride = 4 * Float32Array.BYTES_PER_ELEMENT;
    // location 0: a_position (vec2), location 1: a_texCoord (vec2)
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(
      1,
      2,
      gl.FLOAT,
      false,
      stride,
      2 * Float32Array.BYTES_PER_ELEMENT,
    );

    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    return vao;
  }

  getProgram(vertexSource: string, fragmentSource: string): CompiledProgram {
    const key = `${vertexSource}\0${fragmentSource}`;
    const cached = this.programs.get(key);
    if (cached) {
      return cached;
    }

    const gl = this.gl;
    const vert = this.compileShader(gl.VERTEX_SHADER, vertexSource);
    const frag = this.compileShader(gl.FRAGMENT_SHADER, fragmentSource);
    const program = gl.createProgram();
    if (!program) {
      gl.deleteShader(vert);
      gl.deleteShader(frag);
      throw new FabricError('Failed to create WebGL2 program.');
    }

    gl.attachShader(program, vert);
    gl.attachShader(program, frag);
    // Keep attribute locations aligned with our shared quad VAOs.
    gl.bindAttribLocation(program, 0, 'a_position');
    gl.bindAttribLocation(program, 1, 'a_texCoord');
    gl.linkProgram(program);

    gl.deleteShader(vert);
    gl.deleteShader(frag);

    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(program) || 'unknown link error';
      gl.deleteProgram(program);
      throw new FabricError(`WebGL2 program link error: ${log}`);
    }

    const uniformLocations = new Map<string, WebGLUniformLocation | null>();
    const uniformCount = gl.getProgramParameter(
      program,
      gl.ACTIVE_UNIFORMS,
    ) as number;
    for (let i = 0; i < uniformCount; i++) {
      const info = gl.getActiveUniform(program, i);
      if (info) {
        const name = info.name.replace(/\[0\]$/, '');
        uniformLocations.set(name, gl.getUniformLocation(program, name));
      }
    }

    const attributeLocations = new Map<string, number>();
    const attrCount = gl.getProgramParameter(
      program,
      gl.ACTIVE_ATTRIBUTES,
    ) as number;
    for (let i = 0; i < attrCount; i++) {
      const info = gl.getActiveAttrib(program, i);
      if (info) {
        attributeLocations.set(
          info.name,
          gl.getAttribLocation(program, info.name),
        );
      }
    }

    const compiled: CompiledProgram = {
      program,
      uniformLocations,
      attributeLocations,
    };
    this.programs.set(key, compiled);
    return compiled;
  }

  private compileShader(type: number, source: string): WebGLShader {
    const gl = this.gl;
    const shader = gl.createShader(type);
    if (!shader) {
      throw new FabricError('Failed to create WebGL2 shader.');
    }
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader) || 'unknown compile error';
      const label = type === gl.VERTEX_SHADER ? 'vertex' : 'fragment';
      gl.deleteShader(shader);
      throw new FabricError(`WebGL2 ${label} shader compile error: ${log}`);
    }
    return shader;
  }

  /**
   * Creates or updates a GPU texture from a DOM/canvas/image source.
   * Uses `UNPACK_FLIP_Y_WEBGL = true` and `UNPACK_PREMULTIPLY_ALPHA_WEBGL = true`
   * so external textures match FBO orientation and premultiplied blending.
   */
  uploadTexture(source: GLTextureSource, reuseCached = true): WebGLTexture {
    const gl = this.gl;
    let texture = reuseCached ? this.textures.get(source) : undefined;
    const existed = Boolean(texture);
    if (texture) {
      gl.bindTexture(gl.TEXTURE_2D, texture);
    } else {
      const created = gl.createTexture();
      if (!created) {
        throw new FabricError('Failed to create WebGL2 texture.');
      }
      texture = created;
      this.ownedTextures.add(texture);
      if (reuseCached) {
        this.textures.set(source, texture);
      }
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    }

    const isUnreadyVideo =
      typeof HTMLVideoElement !== 'undefined' &&
      source instanceof HTMLVideoElement &&
      source.readyState < 2;
    if (isUnreadyVideo) {
      if (!existed) {
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA,
          1,
          1,
          0,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          null,
        );
      }
      return texture;
    }

    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    return texture;
  }

  createEmptyTexture(width: number, height: number): WebGLTexture {
    const gl = this.gl;
    const texture = gl.createTexture();
    if (!texture) {
      throw new FabricError('Failed to create WebGL2 texture.');
    }
    this.ownedTextures.add(texture);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      Math.max(1, width),
      Math.max(1, height),
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      null,
    );
    return texture;
  }

  /**
   * Acquires a reusable framebuffer/texture pair of the requested pixel dimensions.
   */
  acquireRenderTarget(width: number, height: number): RenderTarget {
    const w = Math.max(1, Math.round(width));
    const h = Math.max(1, Math.round(height));

    const pooled = this.renderTargets.find(
      (rt) => !rt.inUse && rt.width === w && rt.height === h,
    );
    if (pooled) {
      pooled.inUse = true;
      return pooled;
    }

    const gl = this.gl;
    const texture = this.createEmptyTexture(w, h);
    const framebuffer = gl.createFramebuffer();
    if (!framebuffer) {
      gl.deleteTexture(texture);
      this.ownedTextures.delete(texture);
      throw new FabricError('Failed to create WebGL2 framebuffer.');
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0,
      gl.TEXTURE_2D,
      texture,
      0,
    );
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      gl.deleteFramebuffer(framebuffer);
      gl.deleteTexture(texture);
      this.ownedTextures.delete(texture);
      throw new FabricError(
        `Incomplete WebGL2 framebuffer (status=${status}).`,
      );
    }

    const target: RenderTarget = {
      framebuffer,
      texture,
      width: w,
      height: h,
      inUse: true,
    };
    this.renderTargets.push(target);
    return target;
  }

  releaseRenderTarget(target: RenderTarget): void {
    target.inUse = false;
  }

  dispose(): void {
    const gl = this.gl;
    for (const { program } of this.programs.values()) {
      gl.deleteProgram(program);
    }
    this.programs.clear();

    for (const rt of this.renderTargets) {
      gl.deleteFramebuffer(rt.framebuffer);
    }
    this.renderTargets = [];

    for (const tex of this.ownedTextures) {
      gl.deleteTexture(tex);
    }
    this.ownedTextures.clear();
    this.textures = new WeakMap();

    for (const buf of this.quadBuffers) {
      gl.deleteBuffer(buf);
    }
    this.quadBuffers = [];

    if (this.fullscreenQuadVAO) {
      gl.deleteVertexArray(this.fullscreenQuadVAO);
      this.fullscreenQuadVAO = null;
    }
    if (this.unitQuadVAO) {
      gl.deleteVertexArray(this.unitQuadVAO);
      this.unitQuadVAO = null;
    }
  }
}
