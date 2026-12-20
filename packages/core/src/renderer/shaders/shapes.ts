/**
 * Vertex shader for SDF-rendered centered shapes (`Rect`, `Circle`, `Ellipse`, `Line`, `Triangle`).
 * Uses unit quad positions in `[0..1]`, remapped to centered local pixel coordinates
 * `[-paddedSize/2 .. +paddedSize/2]`.
 */
export const SHAPE_QUAD_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 a_position;
in vec2 a_texCoord;

uniform mat3 u_projection;
uniform mat3 u_transform;
uniform vec2 u_paddedSize;

out vec2 v_localPos;
out vec2 v_texCoord;

void main() {
  vec2 localPos = (a_position - 0.5) * u_paddedSize;
  vec3 clip = u_projection * u_transform * vec3(localPos, 1.0);
  v_localPos = localPos;
  v_texCoord = a_texCoord;
  gl_Position = vec4(clip.xy, 0.0, 1.0);
}
`;

/**
 * Shared GLSL helper for premultiplied fill + stroke compositing from a signed distance.
 */
const COMPOSITE_FILL_STROKE_GLSL = /* glsl */ `
vec4 compositeFillStroke(
  float dist,
  float strokeWidth,
  vec4 fillColor,
  vec4 strokeColor,
  int paintFirstStroke
) {
  float aa = max(fwidth(dist), 0.5);
  float fillAlpha = 1.0 - smoothstep(-aa, aa, dist);
  vec4 fillOut = fillColor * fillAlpha;

  vec4 strokeOut = vec4(0.0);
  if (strokeWidth > 0.0 && strokeColor.a > 0.0) {
    float halfStroke = strokeWidth * 0.5;
    float strokeDist = abs(dist) - halfStroke;
    float strokeAlpha = 1.0 - smoothstep(-aa, aa, strokeDist);
    strokeOut = strokeColor * strokeAlpha;
  }

  if (paintFirstStroke == 1) {
    // Fill over stroke (premultiplied alpha "over" operator)
    return fillOut + strokeOut * (1.0 - fillOut.a);
  }
  // Stroke over fill
  return strokeOut + fillOut * (1.0 - strokeOut.a);
}
`;

/**
 * Anti-aliased SDF fragment shader for `Rect` with optional rounded corners (`rx`, `ry`).
 */
export const ROUNDED_RECT_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_localPos;
uniform vec2 u_halfSize;
uniform vec2 u_radius;
uniform float u_strokeWidth;
uniform vec4 u_fillColor;
uniform vec4 u_strokeColor;
uniform int u_paintFirstStroke;
uniform float u_opacity;

out vec4 outColor;

${COMPOSITE_FILL_STROKE_GLSL}

float sdRoundedBox(vec2 p, vec2 b, float r) {
  vec2 q = abs(p) - b + r;
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

void main() {
  // Clamp radius to halfSize and use geometric mean if rx != ry for smooth corners.
  float r = min(min(u_radius.x, u_radius.y), min(u_halfSize.x, u_halfSize.y));
  float dist = sdRoundedBox(v_localPos, u_halfSize, max(r, 0.0));
  outColor = compositeFillStroke(
    dist,
    u_strokeWidth,
    u_fillColor,
    u_strokeColor,
    u_paintFirstStroke
  ) * u_opacity;
}
`;

/**
 * Anti-aliased SDF fragment shader for `Circle` and `Ellipse`.
 */
export const ELLIPSE_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_localPos;
uniform vec2 u_radii;
uniform float u_strokeWidth;
uniform vec4 u_fillColor;
uniform vec4 u_strokeColor;
uniform int u_paintFirstStroke;
uniform float u_opacity;

out vec4 outColor;

${COMPOSITE_FILL_STROKE_GLSL}

float sdEllipseApprox(vec2 p, vec2 ab) {
  ab = max(ab, vec2(0.001));
  if (abs(ab.x - ab.y) < 0.001) {
    return length(p) - ab.x;
  }
  vec2 q = p / ab;
  float k0 = length(q);
  if (k0 < 1e-6) {
    return -min(ab.x, ab.y);
  }
  float k1 = length(q / ab);
  return k0 * (k0 - 1.0) / max(k1, 1e-6);
}

void main() {
  float dist = sdEllipseApprox(v_localPos, u_radii);
  outColor = compositeFillStroke(
    dist,
    u_strokeWidth,
    u_fillColor,
    u_strokeColor,
    u_paintFirstStroke
  ) * u_opacity;
}
`;

/**
 * Anti-aliased SDF fragment shader for `Line`.
 */
export const LINE_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_localPos;
uniform vec2 u_p1;
uniform vec2 u_p2;
uniform float u_strokeWidth;
uniform vec4 u_strokeColor;
uniform int u_lineCap; // 0 = butt, 1 = round, 2 = square
uniform float u_opacity;

out vec4 outColor;

void main() {
  vec2 pa = v_localPos - u_p1;
  vec2 ba = u_p2 - u_p1;
  float baDot = max(dot(ba, ba), 1e-6);
  float t = dot(pa, ba) / baDot;
  float halfStroke = u_strokeWidth * 0.5;
  float dist;

  if (u_lineCap == 1) {
    float h = clamp(t, 0.0, 1.0);
    dist = length(pa - ba * h) - halfStroke;
  } else {
    float segLen = sqrt(baDot);
    vec2 dir = ba / segLen;
    vec2 perp = vec2(-dir.y, dir.x);
    float along = dot(v_localPos - 0.5 * (u_p1 + u_p2), dir);
    float across = dot(v_localPos - 0.5 * (u_p1 + u_p2), perp);
    float halfLen = segLen * 0.5 + (u_lineCap == 2 ? halfStroke : 0.0);
    vec2 d = abs(vec2(along, across)) - vec2(halfLen, halfStroke);
    dist = length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
  }

  float aa = max(fwidth(dist), 0.5);
  float alpha = 1.0 - smoothstep(-aa, aa, dist);
  outColor = u_strokeColor * alpha * u_opacity;
}
`;

/**
 * Anti-aliased SDF fragment shader for `Triangle` (isosceles pointing up in Y-down space).
 */
export const TRIANGLE_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_localPos;
uniform vec2 u_halfSize;
uniform float u_strokeWidth;
uniform vec4 u_fillColor;
uniform vec4 u_strokeColor;
uniform int u_paintFirstStroke;
uniform float u_opacity;

out vec4 outColor;

${COMPOSITE_FILL_STROKE_GLSL}

float sdTriangle(vec2 p, vec2 p0, vec2 p1, vec2 p2) {
  vec2 e0 = p1 - p0;
  vec2 e1 = p2 - p1;
  vec2 e2 = p0 - p2;
  vec2 v0 = p - p0;
  vec2 v1 = p - p1;
  vec2 v2 = p - p2;
  vec2 pq0 = v0 - e0 * clamp(dot(v0, e0) / max(dot(e0, e0), 1e-6), 0.0, 1.0);
  vec2 pq1 = v1 - e1 * clamp(dot(v1, e1) / max(dot(e1, e1), 1e-6), 0.0, 1.0);
  vec2 pq2 = v2 - e2 * clamp(dot(v2, e2) / max(dot(e2, e2), 1e-6), 0.0, 1.0);
  float s = sign(e0.x * e2.y - e0.y * e2.x);
  vec2 d = min(
    min(
      vec2(dot(pq0, pq0), s * (v0.x * e0.y - v0.y * e0.x)),
      vec2(dot(pq1, pq1), s * (v1.x * e1.y - v1.y * e1.x))
    ),
    vec2(dot(pq2, pq2), s * (v2.x * e2.y - v2.y * e2.x))
  );
  return -sqrt(d.x) * sign(d.y);
}

void main() {
  // Fabric Y-down: apex at top (0, -hy), base at bottom (-hx, +hy) .. (+hx, +hy).
  vec2 p0 = vec2(0.0, -u_halfSize.y);
  vec2 p1 = vec2(u_halfSize.x, u_halfSize.y);
  vec2 p2 = vec2(-u_halfSize.x, u_halfSize.y);
  float dist = sdTriangle(v_localPos, p0, p1, p2);
  outColor = compositeFillStroke(
    dist,
    u_strokeWidth,
    u_fillColor,
    u_strokeColor,
    u_paintFirstStroke
  ) * u_opacity;
}
`;

/**
 * Vertex shader for solid-color triangulated geometry (`Polygon`, `Polyline`, `Path`).
 */
export const SOLID_COLOR_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 a_position;

uniform mat3 u_projection;
uniform mat3 u_transform;

void main() {
  vec3 clip = u_projection * u_transform * vec3(a_position, 1.0);
  gl_Position = vec4(clip.xy, 0.0, 1.0);
}
`;

/**
 * Fragment shader for solid-color triangulated geometry.
 */
export const SOLID_COLOR_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;

uniform vec4 u_color;
uniform float u_opacity;

out vec4 outColor;

void main() {
  outColor = u_color * u_opacity;
}
`;

/**
 * Textured quad vertex shader supporting a UV sub-rectangle (`u_uvRect = (u0, v0, u1, v1)`)
 * for GPU-side `FabricImage` cropping without offscreen 2D canvases.
 */
export const CROP_QUAD_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 a_position;
in vec2 a_texCoord;

uniform mat3 u_projection;
uniform mat3 u_transform;
uniform vec2 u_size;
uniform vec4 u_uvRect;

out vec2 v_texCoord;

void main() {
  vec2 localPos = a_position * u_size;
  vec3 clip = u_projection * u_transform * vec3(localPos, 1.0);
  v_texCoord = mix(u_uvRect.xy, u_uvRect.zw, a_texCoord);
  gl_Position = vec4(clip.xy, 0.0, 1.0);
}
`;
