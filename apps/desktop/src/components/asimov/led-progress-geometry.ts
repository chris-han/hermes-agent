/** LED dimensions are chosen first, in whole display pixels; the strip follows. */
export function getLedProgressGeometry(totalSegments = 24, pixelRatio = 1) {
  const count = Number.isFinite(totalSegments) ? Math.max(1, Math.floor(totalSegments)) : 24
  const ratio = Number.isFinite(pixelRatio) && pixelRatio > 0 ? pixelRatio : 1
  // Ignore floating-point noise at exact integers, e.g. DPR 1.5000000001.
  const segmentDevicePx = Math.max(1, Math.ceil(2 * ratio - 1e-6))
  const gapDevicePx = Math.max(1, Math.round(1 * ratio))
  const trackDevicePx = count * segmentDevicePx + (count - 1) * gapDevicePx

  return {
    count,
    segmentDevicePx,
    gapDevicePx,
    trackDevicePx,
    segmentWidth: segmentDevicePx / ratio,
    gap: gapDevicePx / ratio,
    trackWidth: trackDevicePx / ratio
  }
}
