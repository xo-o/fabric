import type { TMat2D } from '../typedefs';
import { FabricError } from '../util/internals/console';
import { GLResourceManager } from './GLResourceManager';
import { createOrthoMat3, mat2dToMat3 } from './matrix';
import {
  DEFAULT_PASS_FRAGMENT_SHADER,
  DEFAULT_PASS_VERTEX_SHADER,
  DEFAULT_QUAD_VERTEX_SHADER,
  type ShaderEffect,
} from './ShaderEffect';
import type {
  CompiledProgram,
  GLTextureSource,
  RenderTarget,
  ShaderUniformMap,
  WebGLRendererOptions,
} from './types';

/**
 * WebGL2-only renderer that owns a canvas element's `WebGL2RenderingContext`,
 * manages reusable framebuffers, and executes per-object and global shader chains.
 */
export class WebGLRenderer {
  readonly canvas: HTMLCanvasElement;
  readonly gl: WebGL2RenderingContext;
  readonly resources: GLResourceManager;

  width = 0;
  height = 0;
  dpr = 1;
  contextLost = false;

  private projectionMatrix = new Float32Array(9);
  private transformMatrix = new Float32Array(9);
  private activeTarget: RenderTarget | null = null;
  private frameTime = 0;

  private readonly handleContextLost: (e: Event) => void;
  private readonly handleContextRestored: (e: Event) => void;

  constructor(canvas: HTMLCanvasElement, options: WebGLRendererOptions = {}) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      alpha: options.alpha ?? true,
      antialias: options.antialias ?? true,
      stencil: options.stencil ?? true,
      premultipliedAlpha: options.premultipliedAlpha ?? true,
      preserveDrawingBuffer: options.preserveDrawingBuffer ?? false,
      powerPreference: options.powerPreference ?? 'default',
    });

    if (!gl) {
      throw new FabricError(
        'WebGL2 context is required but unavailable in this environment.',
      );
    }

    this.gl = gl;
    this.resources = new GLResourceManager(gl);

    this.handleContextLost = (e: Event) => {
      e.preventDefault();
      this.contextLost = true;
      options.onContextLost?.(e);
    };
    this.handleContextRestored = (e: Event) => {
      this.contextLost = false;
      this.setupState();
      options.onContextRestored?.(e);
    };
    canvas.addEventListener('webglcontextlost', this.handleContextLost, false);
    canvas.addEventListener(
      'webglcontextrestored',
      this.handleContextRestored,
      false,
    );

    this.width = canvas.width;
    this.height = canvas.height;
    this.setupState();
    this.updateProjection();
  }

  private setupState(): void {
    const gl = this.gl;
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    // Premultiplied alpha blending matches UNPACK_PREMULTIPLY_ALPHA_WEBGL=true.
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(0, 0, 0, 0);
  }

  private updateProjection(): void {
    const targetW = this.activeTarget
      ? this.activeTarget.width / this.dpr
      : this.width;
    const targetH = this.activeTarget
      ? this.activeTarget.height / this.dpr
      : this.height;
    createOrthoMat3(targetW, targetH, this.projectionMatrix);
  }

  get pixelWidth(): number {
    return this.canvas.width;
  }

  get pixelHeight(): number {
    return this.canvas.height;
  }

  get activeRenderTarget(): RenderTarget | null {
    return this.activeTarget;
  }

  get projection(): Float32Array {
    return this.projectionMatrix;
  }

  resize(width: number, height: number, dpr = 1): void {
    this.width = width;
    this.height = height;
    this.dpr = dpr;

    const pixelW = Math.max(0, Math.round(width * dpr));
    const pixelH = Math.max(0, Math.round(height * dpr));
    this.canvas.width = pixelW;
    this.canvas.height = pixelH;

    if (!this.activeTarget) {
      this.gl.viewport(0, 0, pixelW, pixelH);
    }
    this.updateProjection();
  }

  clear(r = 0, g = 0, b = 0, a = 0): void {
    const gl = this.gl;
    gl.clearColor(r, g, b, a);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
  }

  setFrameTime(timeSeconds: number): void {
    this.frameTime = timeSeconds;
  }

  bindRenderTarget(target: RenderTarget | null): void {
    const gl = this.gl;
    this.activeTarget = target;
    if (target) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
      gl.viewport(0, 0, target.width, target.height);
    } else {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, this.pixelWidth, this.pixelHeight);
    }
    this.updateProjection();
  }

  /**
   * Draws a textured quad in Fabric's Y-down coordinate space.
   * When `shaders` are provided and enabled, the source texture is processed
   * through the per-object shader chain before compositing onto the active target.
   */
  drawTexturedQuad(
    source: GLTextureSource | WebGLTexture,
    width: number,
    height: number,
    transform: TMat2D,
    opacity = 1,
    shaders?: readonly ShaderEffect[],
  ): void {
    if (this.contextLost || this.gl.isContextLost()) {
      return;
    }
    const texture =
      source instanceof WebGLTexture
        ? source
        : this.resources.uploadTexture(source);

    const activeShaders = shaders?.filter((s) => s.enabled && s.passes > 0);
    if (activeShaders && activeShaders.length > 0) {
      const targetW = Math.max(1, Math.round(width * this.dpr));
      const targetH = Math.max(1, Math.round(height * this.dpr));
      const output = this.applyShaderChain(
        texture,
        targetW,
        targetH,
        activeShaders,
        this.frameTime,
        1,
      );
      this.drawQuadInternal(output.texture, width, height, transform, opacity);
      this.resources.releaseRenderTarget(output);
      return;
    }

    this.drawQuadInternal(texture, width, height, transform, opacity);
  }

  private drawQuadInternal(
    texture: WebGLTexture,
    width: number,
    height: number,
    transform: TMat2D,
    opacity: number,
  ): void {
    const gl = this.gl;
    const compiled = this.resources.getProgram(
      DEFAULT_QUAD_VERTEX_SHADER,
      DEFAULT_PASS_FRAGMENT_SHADER,
    );

    gl.useProgram(compiled.program);
    gl.bindVertexArray(this.resources.unitQuadVAO);

    const projLoc = compiled.uniformLocations.get('u_projection');
    const transformLoc = compiled.uniformLocations.get('u_transform');
    const sizeLoc = compiled.uniformLocations.get('u_size');
    const opacityLoc = compiled.uniformLocations.get('u_opacity');
    const texLoc = compiled.uniformLocations.get('u_texture');

    mat2dToMat3(transform, this.transformMatrix);
    if (projLoc) gl.uniformMatrix3fv(projLoc, false, this.projectionMatrix);
    if (transformLoc)
      gl.uniformMatrix3fv(transformLoc, false, this.transformMatrix);
    if (sizeLoc) gl.uniform2f(sizeLoc, width, height);
    if (opacityLoc) gl.uniform1f(opacityLoc, opacity);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    if (texLoc) gl.uniform1i(texLoc, 0);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
  }

  /**
   * Executes a sequence of `ShaderEffect` passes using ping-pong framebuffers.
   * Returns a pooled `RenderTarget` containing the final output; callers must
   * release it with `resources.releaseRenderTarget(target)` when finished.
   */
  applyShaderChain(
    sourceTexture: WebGLTexture,
    width: number,
    height: number,
    shaders: readonly ShaderEffect[],
    time = this.frameTime,
    finalOpacity = 1,
  ): RenderTarget {
    const active = shaders.filter((s) => s.enabled && s.passes > 0);
    const prevTarget = this.activeTarget;
    const prevBlend = this.gl.isEnabled(this.gl.BLEND);
    this.gl.disable(this.gl.BLEND);

    let readTex = sourceTexture;
    let writeRT = this.resources.acquireRenderTarget(width, height);
    let spareRT: RenderTarget | null = null;

    const totalPasses = active.reduce((sum, s) => sum + s.passes, 0);
    let passIndex = 0;

    try {
      for (const shader of active) {
        const compiled = this.resources.getProgram(
          shader.vertexSource,
          shader.fragmentSource,
        );
        for (let p = 0; p < shader.passes; p++) {
          const isLast = passIndex === totalPasses - 1;
          this.bindRenderTarget(writeRT);
          this.clear(0, 0, 0, 0);
          this.executeFullscreenPass(
            compiled,
            readTex,
            width,
            height,
            time,
            isLast ? finalOpacity : 1,
            shader.uniforms,
          );

          readTex = writeRT.texture;
          if (!isLast) {
            if (!spareRT) {
              spareRT = this.resources.acquireRenderTarget(width, height);
            }
            const nextWrite = spareRT;
            spareRT = writeRT;
            writeRT = nextWrite;
          }
          passIndex++;
        }
      }
      // `readTex` now points to `spareRT.texture`? No: on the last pass we did NOT swap.
      // So `writeRT` always holds the final output.
      if (spareRT) {
        this.resources.releaseRenderTarget(spareRT);
      }
      return writeRT;
    } finally {
      if (prevBlend) this.gl.enable(this.gl.BLEND);
      this.bindRenderTarget(prevTarget);
    }
  }

  /**
   * Renders a scene callback to the screen, or through a ping-pong chain of
   * global `shaders` when any are enabled.
   */
  renderWithGlobalShaders(
    shaders: readonly ShaderEffect[],
    drawScene: () => void,
    time = this.frameTime,
  ): void {
    if (this.contextLost || this.gl.isContextLost()) {
      return;
    }
    const active = shaders.filter((s) => s.enabled && s.passes > 0);
    if (active.length === 0) {
      this.bindRenderTarget(null);
      drawScene();
      return;
    }

    const w = Math.max(1, this.pixelWidth);
    const h = Math.max(1, this.pixelHeight);
    const sceneRT = this.resources.acquireRenderTarget(w, h);
    let outputRT: RenderTarget | null = null;
    try {
      this.bindRenderTarget(sceneRT);
      this.clear(0, 0, 0, 0);
      drawScene();
      outputRT = this.applyShaderChain(sceneRT.texture, w, h, active, time, 1);
      this.bindRenderTarget(null);
      this.clear(0, 0, 0, 0);
      this.blitToScreen(outputRT.texture);
    } finally {
      this.resources.releaseRenderTarget(sceneRT);
      if (outputRT) {
        this.resources.releaseRenderTarget(outputRT);
      }
    }
  }

  blitToScreen(texture: WebGLTexture, opacity = 1): void {
    const gl = this.gl;
    const compiled = this.resources.getProgram(
      DEFAULT_PASS_VERTEX_SHADER,
      DEFAULT_PASS_FRAGMENT_SHADER,
    );
    const prevBlend = gl.isEnabled(gl.BLEND);
    gl.disable(gl.BLEND);
    this.executeFullscreenPass(
      compiled,
      texture,
      this.pixelWidth,
      this.pixelHeight,
      this.frameTime,
      opacity,
    );
    if (prevBlend) gl.enable(gl.BLEND);
  }

  private executeFullscreenPass(
    compiled: CompiledProgram,
    sourceTexture: WebGLTexture,
    width: number,
    height: number,
    time: number,
    opacity: number,
    customUniforms?: ShaderUniformMap,
  ): void {
    const gl = this.gl;
    gl.useProgram(compiled.program);
    gl.bindVertexArray(this.resources.fullscreenQuadVAO);

    const texLoc = compiled.uniformLocations.get('u_texture');
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, sourceTexture);
    if (texLoc) gl.uniform1i(texLoc, 0);
    let nextTextureUnit = 1;

    const resLoc = compiled.uniformLocations.get('u_resolution');
    if (resLoc) gl.uniform2f(resLoc, width, height);

    const timeLoc = compiled.uniformLocations.get('u_time');
    if (timeLoc) gl.uniform1f(timeLoc, time);

    const opacityLoc = compiled.uniformLocations.get('u_opacity');
    if (opacityLoc) gl.uniform1f(opacityLoc, opacity);

    if (customUniforms) {
      for (const [name, value] of Object.entries(customUniforms)) {
        const loc = compiled.uniformLocations.get(name);
        if (!loc) continue;
        nextTextureUnit = this.bindUniformValue(loc, value, nextTextureUnit);
      }
    }

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
  }

  private bindUniformValue(
    location: WebGLUniformLocation,
    value: ShaderUniformMap[string],
    textureUnit: number,
  ): number {
    const gl = this.gl;
    if (typeof value === 'boolean') {
      gl.uniform1i(location, value ? 1 : 0);
      return textureUnit;
    }
    if (typeof value === 'number') {
      gl.uniform1f(location, value);
      return textureUnit;
    }
    if (value instanceof WebGLTexture) {
      gl.activeTexture(gl.TEXTURE0 + textureUnit);
      gl.bindTexture(gl.TEXTURE_2D, value);
      gl.uniform1i(location, textureUnit);
      return textureUnit + 1;
    }
    if (value instanceof Int32Array) {
      if (value.length === 1) gl.uniform1iv(location, value);
      else if (value.length === 2) gl.uniform2iv(location, value);
      else if (value.length === 3) gl.uniform3iv(location, value);
      else if (value.length === 4) gl.uniform4iv(location, value);
      else gl.uniform1iv(location, value);
      return textureUnit;
    }
    // number[] or Float32Array
    const arr = value instanceof Float32Array ? value : new Float32Array(value);
    if (arr.length === 1) gl.uniform1fv(location, arr);
    else if (arr.length === 2) gl.uniform2fv(location, arr);
    else if (arr.length === 3) gl.uniform3fv(location, arr);
    else if (arr.length === 4) gl.uniform4fv(location, arr);
    else if (arr.length === 9) gl.uniformMatrix3fv(location, false, arr);
    else if (arr.length === 16) gl.uniformMatrix4fv(location, false, arr);
    else gl.uniform1fv(location, arr);
    return textureUnit;
  }

  dispose(releaseContext = false): void {
    this.canvas.removeEventListener(
      'webglcontextlost',
      this.handleContextLost,
      false,
    );
    this.canvas.removeEventListener(
      'webglcontextrestored',
      this.handleContextRestored,
      false,
    );
    this.resources.dispose();
    // Optionally release the browser WebGL2 context slot (safe once the canvas
    // element is being torn down and its pixels will no longer be read).
    if (releaseContext && !this.gl.isContextLost()) {
      this.gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
  }
}
