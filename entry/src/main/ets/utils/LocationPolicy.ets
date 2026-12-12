const SLOW_SPEED_KMH = 3;
const SLOW_SAMPLING_INTERVAL_MS = 4000;
const GEOCODE_MIN_DISTANCE_M = 200;
const GEOCODE_MIN_INTERVAL_MS = 45000;
const EARTH_RADIUS_M = 6371000;

export interface GeoPoint {
  latitude: number;
  longitude: number;
  timestamp: number;
}

/** m/s 转 km/h；无效或负值返回 -1 表示速度未知 */
export function mpsToKmh(mps: number): number {
  if (!isFinite(mps) || mps < 0) {
    return -1;
  }
  return mps * 3.6;
}

/**
 * 根据车速调整抽帧间隔：车速 < 3km/h（红灯/堵车）降频至 4000ms 省电防热；
 * 速度未知（<0 或 NaN）时保持基础间隔。
 */
export function computeSamplingIntervalMs(speedKmh: number, baseIntervalMs: number): number {
  if (!isFinite(speedKmh) || speedKmh < 0) {
    return baseIntervalMs;
  }
  if (speedKmh < SLOW_SPEED_KMH) {
    return Math.max(baseIntervalMs, SLOW_SAMPLING_INTERVAL_MS);
  }
  return baseIntervalMs;
}

/** 两点间球面距离（米） */
export function haversineMeters(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const toRad = (deg: number): number => (deg * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
  return 2 * EARTH_RADIUS_M * Math.asin(Math.min(1, Math.sqrt(a)));
}

/** 逆地理编码节流：首次、移动 > 200m 或距上次 >= 45s 时才触发 */
export function shouldReverseGeocode(
  last: GeoPoint | null,
  latitude: number,
  longitude: number,
  timestamp: number
): boolean {
  if (!last) {
    return true;
  }
  const elapsed = timestamp - last.timestamp;
  if (elapsed < 0) {
    return false;
  }
  if (elapsed >= GEOCODE_MIN_INTERVAL_MS) {
    return true;
  }
  return haversineMeters(last.latitude, last.longitude, latitude, longitude) > GEOCODE_MIN_DISTANCE_M;
}
