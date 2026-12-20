import { Color } from '../color/Color';

export type RGBA = [number, number, number, number];

/**
 * Parses a CSS color string into normalized `[r, g, b, a]` in `[0, 1]`.
 * Returns `null` when the color is empty or not a string (e.g. a Gradient/Pattern filler).
 */
export function parseColorToRGBA(
  color: unknown,
  opacityMultiplier = 1,
): RGBA | null {
  if (typeof color !== 'string' || !color || color === 'transparent') {
    return null;
  }
  const source = new Color(color).getSource();
  const a = Math.max(0, Math.min(1, source[3] * opacityMultiplier));
  return [source[0] / 255, source[1] / 255, source[2] / 255, a];
}

/**
 * Parses a CSS color string into **premultiplied** normalized `[r*a, g*a, b*a, a]`.
 * Returns `[0, 0, 0, 0]` when empty/transparent/non-string.
 */
export function parseColorToPremultipliedRGBA(
  color: unknown,
  opacityMultiplier = 1,
): RGBA {
  const rgba = parseColorToRGBA(color, opacityMultiplier);
  if (!rgba) {
    return [0, 0, 0, 0];
  }
  const a = rgba[3];
  return [rgba[0] * a, rgba[1] * a, rgba[2] * a, a];
}
