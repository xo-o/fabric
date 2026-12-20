import type { TMat2D } from '../typedefs';

/**
 * Column-major 3x3 orthographic projection mapping Fabric's Y-down pixel space
 * `(0, 0) .. (width, height)` to WebGL NDC `(-1, +1) .. (+1, -1)`.
 */
export function createOrthoMat3(
  width: number,
  height: number,
  out: Float32Array = new Float32Array(9),
): Float32Array {
  const sx = width > 0 ? 2 / width : 0;
  const sy = height > 0 ? -2 / height : 0;
  out[0] = sx;
  out[1] = 0;
  out[2] = 0;
  out[3] = 0;
  out[4] = sy;
  out[5] = 0;
  out[6] = -1;
  out[7] = 1;
  out[8] = 1;
  return out;
}

/**
 * Converts a Fabric 2D affine matrix `[a, b, c, d, e, f]` into a column-major 3x3 matrix.
 */
export function mat2dToMat3(
  m: TMat2D,
  out: Float32Array = new Float32Array(9),
): Float32Array {
  out[0] = m[0];
  out[1] = m[1];
  out[2] = 0;
  out[3] = m[2];
  out[4] = m[3];
  out[5] = 0;
  out[6] = m[4];
  out[7] = m[5];
  out[8] = 1;
  return out;
}

/**
 * Multiplies two column-major 3x3 matrices: `out = a * b`.
 */
export function multiplyMat3(
  a: Float32Array,
  b: Float32Array,
  out: Float32Array = new Float32Array(9),
): Float32Array {
  const a00 = a[0];
  const a01 = a[1];
  const a02 = a[2];
  const a10 = a[3];
  const a11 = a[4];
  const a12 = a[5];
  const a20 = a[6];
  const a21 = a[7];
  const a22 = a[8];

  const b00 = b[0];
  const b01 = b[1];
  const b02 = b[2];
  const b10 = b[3];
  const b11 = b[4];
  const b12 = b[5];
  const b20 = b[6];
  const b21 = b[7];
  const b22 = b[8];

  out[0] = a00 * b00 + a10 * b01 + a20 * b02;
  out[1] = a01 * b00 + a11 * b01 + a21 * b02;
  out[2] = a02 * b00 + a12 * b01 + a22 * b02;

  out[3] = a00 * b10 + a10 * b11 + a20 * b12;
  out[4] = a01 * b10 + a11 * b11 + a21 * b12;
  out[5] = a02 * b10 + a12 * b11 + a22 * b12;

  out[6] = a00 * b20 + a10 * b21 + a20 * b22;
  out[7] = a01 * b20 + a11 * b21 + a21 * b22;
  out[8] = a02 * b20 + a12 * b21 + a22 * b22;
  return out;
}
