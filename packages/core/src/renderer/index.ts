export { WebGLRenderer } from './WebGLRenderer';
export { GLResourceManager } from './GLResourceManager';
export { SceneRenderer } from './SceneRenderer';
export {
  buildTextCacheKey,
  computeCursorRect,
  computeSelectionRects,
  getTextRasterPadding,
  TextTextureCache,
} from './textRenderer';
export type { TextLikeObject, TextOverlayRect } from './textRenderer';
export {
  decodeRGBToObjectId,
  encodeObjectIdToNormalizedRGBA,
  encodeObjectIdToRGB,
  HitTestPicker,
  logicalToGLPixelCoord,
  MAX_PICKABLE_OBJECT_ID,
} from './hitTest';
export {
  buildDashedSegments,
  computeSelectionBoxRect,
  OverlayRenderer,
} from './overlayRenderer';
export type { ControlStyleOptions, SelectionBoxRect } from './overlayRenderer';
export {
  BrushRenderer,
  buildBrushStrokeMesh,
  smoothBrushPoints,
} from './brushRenderer';
export type { BrushStrokeStyle } from './brushRenderer';
export {
  applyCompositeOperation,
  getSeparableBlendModeId,
  SEPARABLE_BLEND_MODE_MAP,
} from './blending';
export {
  packGradientStops,
  getPatternRepeatModeId,
  createMaskCompositeEffect,
  createGaussianBlurEffects,
  createShadowTintEffect,
} from './effects';
export type {
  GradientStopInput,
  PackedGradientStops,
  PatternRepeatString,
} from './effects';
export {
  GAUSSIAN_BLUR_FRAGMENT_SHADER,
  GRADIENT_FRAGMENT_SHADER,
  MASK_COMPOSITE_FRAGMENT_SHADER,
  MAX_GRADIENT_STOPS,
  PATTERN_FRAGMENT_SHADER,
  SEPARABLE_BLEND_FRAGMENT_SHADER,
  SHADOW_TINT_FRAGMENT_SHADER,
} from './shaders/effects';
export {
  ShaderEffect,
  DEFAULT_PASS_FRAGMENT_SHADER,
  DEFAULT_PASS_VERTEX_SHADER,
  DEFAULT_QUAD_VERTEX_SHADER,
} from './ShaderEffect';
export {
  upgradeLegacyFilterShader,
  createFilterShaderEffect,
  createInvertShader,
  createBrightnessShader,
  createContrastShader,
  createSaturationShader,
  createVibranceShader,
  createGrayscaleShader,
} from './filterBridge';
export { parseColorToRGBA, parseColorToPremultipliedRGBA } from './colorUtils';
export { triangulatePolygon, extrudePolyline } from './triangulate';
export type { Point2D } from './triangulate';
export type { RGBA } from './colorUtils';
export { createOrthoMat3, mat2dToMat3, multiplyMat3 } from './matrix';
export type {
  CompiledProgram,
  GLTextureSource,
  RenderTarget,
  ShaderEffectOptions,
  ShaderUniformMap,
  ShaderUniformValue,
  WebGLRendererOptions,
} from './types';
