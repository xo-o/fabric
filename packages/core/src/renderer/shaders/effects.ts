/**
 * Fragment shader that masks `u_texture` using `u_maskTexture`'s alpha channel.
 * Supports normal (`destination-in`) and inverted (`destination-out`) clipping.
 */
export const MASK_COMPOSITE_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_texCoord;
uniform sampler2D u_texture;
uniform sampler2D u_maskTexture;
uniform int u_inverted;
uniform float u_opacity;

out vec4 outColor;

void main() {
  vec4 src = texture(u_texture, v_texCoord);
  float maskAlpha = texture(u_maskTexture, v_texCoord).a;
  float factor = u_inverted == 1 ? (1.0 - maskAlpha) : maskAlpha;
  outColor = src * factor * u_opacity;
}
`;

/**
 * Separable Gaussian blur shader used for `Shadow` and soft masks.
 * `u_radius` is in framebuffer pixels and matches Canvas 2D `shadowBlur`
 * (`sigma = u_radius * 0.5`).
 * Run twice: once with `u_direction = (1, 0)` and once with `(0, 1)`.
 */
export const GAUSSIAN_BLUR_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_texCoord;
uniform sampler2D u_texture;
uniform vec2 u_resolution;
uniform vec2 u_direction;
uniform float u_radius;

out vec4 outColor;

void main() {
  if (u_radius <= 0.001) {
    outColor = texture(u_texture, v_texCoord);
    return;
  }

  vec2 texel = u_direction / max(u_resolution, vec2(1.0));
  float sigma = max(u_radius * 0.5, 0.25);
  float halfWidth = sigma * 3.0;
  float stepSize = max(halfWidth / 16.0, 1.0);
  float invTwoSigmaSq = 1.0 / (2.0 * sigma * sigma);

  vec4 sum = texture(u_texture, v_texCoord);
  float weightSum = 1.0;

  for (int i = 1; i <= 16; i++) {
    float dist = float(i) * stepSize;
    if (dist > halfWidth + stepSize) {
      break;
    }
    float w = exp(-dist * dist * invTwoSigmaSq);
    vec2 offset = texel * dist;
    sum += (texture(u_texture, v_texCoord + offset) + texture(u_texture, v_texCoord - offset)) * w;
    weightSum += 2.0 * w;
  }

  outColor = sum / weightSum;
}
`;

/**
 * Tints an alpha silhouette texture with a premultiplied shadow color.
 */
export const SHADOW_TINT_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_texCoord;
uniform sampler2D u_texture;
uniform vec4 u_shadowColor;
uniform float u_opacity;

out vec4 outColor;

void main() {
  float a = texture(u_texture, v_texCoord).a;
  outColor = u_shadowColor * a * u_opacity;
}
`;

/**
 * Maximum number of color stops supported directly in the gradient fragment shader.
 */
export const MAX_GRADIENT_STOPS = 16;

/**
 * Linear and radial gradient fragment shader with up to 16 stops.
 * Outputs premultiplied RGBA.
 */
export const GRADIENT_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_texCoord;

uniform int u_gradientType; // 0 = linear, 1 = radial
uniform vec2 u_coords0;     // linear: (x1, y1), radial: (x1, y1)
uniform vec2 u_coords1;     // linear: (x2, y2), radial: (x2, y2)
uniform vec2 u_radii;       // radial: (r1, r2)
uniform int u_stopCount;
uniform float u_stopOffsets[${MAX_GRADIENT_STOPS}];
uniform vec4 u_stopColors[${MAX_GRADIENT_STOPS}];
uniform float u_opacity;

out vec4 outColor;

vec4 sampleStops(float t) {
  float clamped = clamp(t, 0.0, 1.0);
  if (u_stopCount <= 0) {
    return vec4(0.0);
  }
  if (clamped <= u_stopOffsets[0] || u_stopCount == 1) {
    return u_stopColors[0];
  }
  for (int i = 1; i < ${MAX_GRADIENT_STOPS}; i++) {
    if (i >= u_stopCount) {
      break;
    }
    float prevOff = u_stopOffsets[i - 1];
    float currOff = u_stopOffsets[i];
    if (clamped <= currOff) {
      float span = max(currOff - prevOff, 1e-6);
      float f = (clamped - prevOff) / span;
      return mix(u_stopColors[i - 1], u_stopColors[i], f);
    }
  }
  return u_stopColors[u_stopCount - 1];
}

void main() {
  // Flip V back to Y-down normalized coords for Fabric gradient coordinates.
  vec2 p = vec2(v_texCoord.x, 1.0 - v_texCoord.y);
  float t = 0.0;
  if (u_gradientType == 0) {
    vec2 dir = u_coords1 - u_coords0;
    float lenSq = max(dot(dir, dir), 1e-6);
    t = dot(p - u_coords0, dir) / lenSq;
  } else {
    float d = length(p - u_coords1);
    float rSpan = max(u_radii.y - u_radii.x, 1e-6);
    t = (d - u_radii.x) / rSpan;
  }
  vec4 c = sampleStops(t);
  outColor = vec4(c.rgb * c.a, c.a) * u_opacity;
}
`;

/**
 * Tiled pattern fragment shader supporting `repeat`, `repeat-x`, `repeat-y`,
 * `no-repeat`, and an inverse UV transform matrix.
 */
export const PATTERN_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_texCoord;
uniform sampler2D u_patternTexture;
uniform mat3 u_patternInverseTransform;
uniform vec2 u_patternSize;
uniform vec2 u_targetSize;
uniform int u_repeatMode; // 0 = repeat, 1 = repeat-x, 2 = repeat-y, 3 = no-repeat
uniform float u_opacity;

out vec4 outColor;

void main() {
  vec2 pixelPos = vec2(v_texCoord.x, 1.0 - v_texCoord.y) * u_targetSize;
  vec2 patPos = (u_patternInverseTransform * vec3(pixelPos, 1.0)).xy;
  vec2 uv = patPos / max(u_patternSize, vec2(1.0));

  bool outX = uv.x < 0.0 || uv.x > 1.0;
  bool outY = uv.y < 0.0 || uv.y > 1.0;

  if (u_repeatMode == 0) {
    uv = fract(uv);
  } else if (u_repeatMode == 1) {
    if (outY) {
      outColor = vec4(0.0);
      return;
    }
    uv.x = fract(uv.x);
  } else if (u_repeatMode == 2) {
    if (outX) {
      outColor = vec4(0.0);
      return;
    }
    uv.y = fract(uv.y);
  } else if (outX || outY) {
    outColor = vec4(0.0);
    return;
  }

  // Flip Y back to WebGL texture orientation.
  vec2 sampledUV = vec2(uv.x, 1.0 - uv.y);
  outColor = texture(u_patternTexture, sampledUV) * u_opacity;
}
`;

/**
 * Vertex shader for masked object-local `Pattern` fills (matches `GRADIENT_VERTEX_SHADER`).
 */
export const PATTERN_FILL_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 a_position;
in vec2 a_texCoord;

uniform mat3 u_projection;
uniform mat3 u_transform;
uniform vec2 u_size;

out vec2 v_localPos;
out vec2 v_texCoord;

void main() {
  vec2 localPos = (a_position - 0.5) * u_size;
  vec3 clip = u_projection * u_transform * vec3(localPos, 1.0);
  v_localPos = localPos;
  v_texCoord = a_texCoord;
  gl_Position = vec4(clip.xy, 0.0, 1.0);
}
`;

/**
 * Fragment shader for masked object-local `Pattern` fills with repeat modes
 * and `patternTransform` / `offsetX` / `offsetY` support.
 */
export const PATTERN_FILL_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_localPos;
in vec2 v_texCoord;

uniform sampler2D u_patternTexture;
uniform sampler2D u_maskTexture;
uniform mat3 u_patternInverseTransform;
uniform vec2 u_patternSize;
uniform int u_repeatMode; // 0 = repeat, 1 = repeat-x, 2 = repeat-y, 3 = no-repeat
uniform float u_opacity;

out vec4 outColor;

void main() {
  float maskAlpha = texture(u_maskTexture, v_texCoord).a;
  if (maskAlpha <= 0.001) {
    outColor = vec4(0.0);
    return;
  }

  vec2 patPos = (u_patternInverseTransform * vec3(v_localPos, 1.0)).xy;
  vec2 uv = patPos / max(u_patternSize, vec2(1.0));

  bool outX = uv.x < 0.0 || uv.x > 1.0;
  bool outY = uv.y < 0.0 || uv.y > 1.0;

  if (u_repeatMode == 0) {
    uv = fract(uv);
  } else if (u_repeatMode == 1) {
    if (outY) {
      outColor = vec4(0.0);
      return;
    }
    uv.x = fract(uv.x);
  } else if (u_repeatMode == 2) {
    if (outX) {
      outColor = vec4(0.0);
      return;
    }
    uv.y = fract(uv.y);
  } else if (outX || outY) {
    outColor = vec4(0.0);
    return;
  }

  vec2 sampledUV = vec2(uv.x, 1.0 - uv.y);
  outColor = texture(u_patternTexture, sampledUV) * maskAlpha * u_opacity;
}
`;

/**
 * Separable blend-mode compositor shader (`normal`, `multiply`, `screen`,
 * `overlay`, `darken`, `lighten`) for premultiplied RGBA source & destination.
 */
export const SEPARABLE_BLEND_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_texCoord;
uniform sampler2D u_srcTexture;
uniform sampler2D u_dstTexture;
uniform int u_blendMode;
uniform float u_opacity;

out vec4 outColor;

vec3 blendChannel(vec3 dst, vec3 src, int mode) {
  if (mode == 1) return dst * src; // multiply
  if (mode == 2) return dst + src - dst * src; // screen
  if (mode == 3) { // overlay
    return mix(
      2.0 * dst * src,
      1.0 - 2.0 * (1.0 - dst) * (1.0 - src),
      step(0.5, dst)
    );
  }
  if (mode == 4) return min(dst, src); // darken
  if (mode == 5) return max(dst, src); // lighten
  return src; // normal
}

void main() {
  vec4 s = texture(u_srcTexture, v_texCoord) * u_opacity;
  vec4 d = texture(u_dstTexture, v_texCoord);

  vec3 sRgb = s.a > 0.0001 ? s.rgb / s.a : vec3(0.0);
  vec3 dRgb = d.a > 0.0001 ? d.rgb / d.a : vec3(0.0);
  vec3 blended = blendChannel(dRgb, sRgb, u_blendMode);

  float outA = s.a + d.a * (1.0 - s.a);
  vec3 outRgb = s.rgb * (1.0 - d.a) + d.rgb * (1.0 - s.a) + blended * s.a * d.a;
  outColor = vec4(outRgb, outA);
}
`;
