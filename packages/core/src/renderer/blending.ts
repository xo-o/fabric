/**
 * Maps Canvas 2D `globalCompositeOperation` Porter-Duff modes to WebGL2
 * premultiplied-alpha blend functions (`gl.blendFuncSeparate` + `gl.FUNC_ADD`).
 */
export function applyCompositeOperation(
  gl: WebGL2RenderingContext,
  operation: GlobalCompositeOperation = 'source-over',
): boolean {
  gl.enable(gl.BLEND);
  gl.blendEquation(gl.FUNC_ADD);

  switch (operation) {
    case 'source-over':
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      return true;
    case 'source-in':
      gl.blendFunc(gl.DST_ALPHA, gl.ZERO);
      return true;
    case 'source-out':
      gl.blendFunc(gl.ONE_MINUS_DST_ALPHA, gl.ZERO);
      return true;
    case 'source-atop':
      gl.blendFunc(gl.DST_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      return true;
    case 'destination-over':
      gl.blendFunc(gl.ONE_MINUS_DST_ALPHA, gl.ONE);
      return true;
    case 'destination-in':
      gl.blendFunc(gl.ZERO, gl.SRC_ALPHA);
      return true;
    case 'destination-out':
      gl.blendFunc(gl.ZERO, gl.ONE_MINUS_SRC_ALPHA);
      return true;
    case 'destination-atop':
      gl.blendFunc(gl.ONE_MINUS_DST_ALPHA, gl.SRC_ALPHA);
      return true;
    case 'lighter':
      gl.blendFunc(gl.ONE, gl.ONE);
      return true;
    case 'copy':
      gl.blendFunc(gl.ONE, gl.ZERO);
      return true;
    case 'xor':
      gl.blendFunc(gl.ONE_MINUS_DST_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      return true;
    default:
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      return false;
  }
}

export const SEPARABLE_BLEND_MODE_MAP: Readonly<Record<string, number>> = {
  normal: 0,
  'source-over': 0,
  multiply: 1,
  screen: 2,
  overlay: 3,
  darken: 4,
  lighten: 5,
};

export function getSeparableBlendModeId(
  operation: GlobalCompositeOperation = 'source-over',
): number {
  return SEPARABLE_BLEND_MODE_MAP[operation] ?? 0;
}
