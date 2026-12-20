import { parseColorToRGBA } from '../colorUtils';

export interface GradientColorStopLike {
  offset: number;
  color: string;
}

export interface GradientLike {
  type: 'linear' | 'radial';
  gradientUnits?: 'pixels' | 'percentage';
  offsetX?: number;
  offsetY?: number;
  gradientTransform?: number[] | null;
  coords: {
    x1?: number;
    y1?: number;
    x2?: number;
    y2?: number;
    r1?: number;
    r2?: number;
  };
  colorStops: GradientColorStopLike[];
}

export function isGradientLike(value: unknown): value is GradientLike {
  if (!value || typeof value !== 'object') {
    return false;
  }
  const v = value as Partial<GradientLike>;
  return (
    (v.type === 'linear' || v.type === 'radial') &&
    Array.isArray(v.colorStops) &&
    Boolean(v.coords)
  );
}

/**
 * Builds a 1D premultiplied RGBA8 color ramp from Fabric `Gradient.colorStops`.
 */
export function buildGradientRampData(
  stops: readonly GradientColorStopLike[],
  width = 256,
): Uint8Array {
  const data = new Uint8Array(width * 4);
  if (stops.length === 0) {
    return data;
  }

  const parsed = stops
    .map((s) => ({
      offset: Math.max(0, Math.min(1, Number(s.offset) || 0)),
      rgba: parseColorToRGBA(s.color) ?? [0, 0, 0, 0],
    }))
    .sort((a, b) => a.offset - b.offset);

  for (let i = 0; i < width; i++) {
    const t = width === 1 ? 0 : i / (width - 1);
    let rgba: [number, number, number, number];

    if (t <= parsed[0].offset) {
      rgba = parsed[0].rgba;
    } else if (t >= parsed[parsed.length - 1].offset) {
      rgba = parsed[parsed.length - 1].rgba;
    } else {
      let lo = parsed[0];
      let hi = parsed[parsed.length - 1];
      for (let j = 0; j < parsed.length - 1; j++) {
        if (t >= parsed[j].offset && t <= parsed[j + 1].offset) {
          lo = parsed[j];
          hi = parsed[j + 1];
          break;
        }
      }
      const span = hi.offset - lo.offset;
      const f = span > 1e-6 ? (t - lo.offset) / span : 0;
      rgba = [
        lo.rgba[0] + (hi.rgba[0] - lo.rgba[0]) * f,
        lo.rgba[1] + (hi.rgba[1] - lo.rgba[1]) * f,
        lo.rgba[2] + (hi.rgba[2] - lo.rgba[2]) * f,
        lo.rgba[3] + (hi.rgba[3] - lo.rgba[3]) * f,
      ];
    }

    const a = Math.max(0, Math.min(1, rgba[3]));
    const idx = i * 4;
    data[idx] = Math.round(Math.max(0, Math.min(1, rgba[0] * a)) * 255);
    data[idx + 1] = Math.round(Math.max(0, Math.min(1, rgba[1] * a)) * 255);
    data[idx + 2] = Math.round(Math.max(0, Math.min(1, rgba[2] * a)) * 255);
    data[idx + 3] = Math.round(a * 255);
  }

  return data;
}

export const GRADIENT_VERTEX_SHADER = /* glsl */ `#version 300 es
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

export const GRADIENT_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_localPos;
in vec2 v_texCoord;

uniform sampler2D u_mask;
uniform sampler2D u_ramp;
uniform int u_gradientType; // 0 = linear, 1 = radial
uniform vec2 u_p0;
uniform vec2 u_p1;
uniform vec2 u_radii; // (r0, r1)
uniform mat3 u_invGradTransform;
uniform float u_opacity;

out vec4 outColor;

void main() {
  float maskAlpha = texture(u_mask, v_texCoord).a;
  if (maskAlpha <= 0.001) {
    discard;
  }

  vec2 p = (u_invGradTransform * vec3(v_localPos, 1.0)).xy;
  float t = 0.0;

  if (u_gradientType == 0) {
    vec2 d = u_p1 - u_p0;
    float denom = dot(d, d);
    if (denom > 1e-6) {
      t = clamp(dot(p - u_p0, d) / denom, 0.0, 1.0);
    }
  } else {
    // Two-circle radial gradient matching HTML5 Canvas createRadialGradient
    vec2 c0 = u_p0;
    vec2 c1 = u_p1;
    float r0 = max(0.0, u_radii.x);
    float r1 = max(0.0, u_radii.y);
    vec2 cd = c1 - c0;
    float dr = r1 - r0;
    vec2 pd = p - c0;

    float a = dot(cd, cd) - dr * dr;
    float b = -2.0 * (dot(pd, cd) + r0 * dr);
    float c = dot(pd, pd) - r0 * r0;

    if (abs(a) < 1e-6) {
      if (abs(b) > 1e-6) {
        t = -c / b;
      }
    } else {
      float disc = b * b - 4.0 * a * c;
      if (disc < 0.0) {
        discard;
      }
      float sq = sqrt(disc);
      float t1 = (-b + sq) / (2.0 * a);
      float t2 = (-b - sq) / (2.0 * a);
      float rAt1 = r0 + t1 * dr;
      float rAt2 = r0 + t2 * dr;
      if (rAt1 >= 0.0 && rAt2 >= 0.0) {
        t = max(t1, t2);
      } else if (rAt1 >= 0.0) {
        t = t1;
      } else if (rAt2 >= 0.0) {
        t = t2;
      } else {
        discard;
      }
    }
    t = clamp(t, 0.0, 1.0);
  }

  vec4 gradColor = texture(u_ramp, vec2(t, 0.5));
  outColor = gradColor * maskAlpha * u_opacity;
}
`;
