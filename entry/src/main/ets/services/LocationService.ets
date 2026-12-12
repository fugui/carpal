import { geoLocationManager } from '@kit.LocationKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { LocationSnapshot } from '../models/CarPalTypes';
import { GeoPoint, mpsToKmh, shouldReverseGeocode } from '../utils/LocationPolicy';

const DOMAIN = 0x0001;
const TAG = 'CarPalLocation';

export type LocationUpdateListener = (snapshot: LocationSnapshot) => void;

/**
 * 定位与车速服务：订阅系统位置回调，输出经纬度、车速与（可选）道路名称。
 * 隐私：位置仅在本机内存与本地 RDB 中使用；逆地理编码依赖系统服务，默认关闭。
 */
export class LocationService {
  private readonly enableReverseGeocode: boolean;
  private tracking: boolean = false;
  private listener: LocationUpdateListener | undefined = undefined;
  private lastGeocodePoint: GeoPoint | null = null;
  private geocodeInFlight: boolean = false;
  private snapshot: LocationSnapshot = {
    latitude: 0,
    longitude: 0,
    speedKmh: -1,
    roadName: '',
    timestamp: 0
  };

  constructor(enableReverseGeocode: boolean = false) {
    this.enableReverseGeocode = enableReverseGeocode;
  }

  getCurrentSnapshot(): LocationSnapshot {
    return {
      latitude: this.snapshot.latitude,
      longitude: this.snapshot.longitude,
      speedKmh: this.snapshot.speedKmh,
      roadName: this.snapshot.roadName,
      timestamp: this.snapshot.timestamp
    };
  }

  /** 是否已拿到有效定位（排除 0,0 初始值） */
  hasFix(): boolean {
    return this.snapshot.timestamp > 0;
  }

  startTracking(onUpdate: LocationUpdateListener): void {
    if (this.tracking) {
      this.listener = onUpdate;
      return;
    }
    this.listener = onUpdate;
    if (!canIUse('SystemCapability.Location.Location.Core')) {
      hilog.warn(DOMAIN, TAG, '当前设备不支持定位能力');
      return;
    }
    const request: geoLocationManager.LocationRequest = {
      priority: geoLocationManager.LocationRequestPriority.FIRST_FIX,
      scenario: geoLocationManager.LocationRequestScenario.NAVIGATION,
      timeInterval: 1,
      distanceInterval: 0,
      maxAccuracy: 0
    };
    try {
      geoLocationManager.on('locationChange', request, (location: geoLocationManager.Location) => {
        this.handleLocation(location);
      });
      this.tracking = true;
    } catch (error) {
      const err = error as BusinessError;
      hilog.warn(DOMAIN, TAG, '启动定位失败 code=%{public}d msg=%{public}s', err.code, err.message);
    }
  }

  stopTracking(): void {
    if (!this.tracking) {
      return;
    }
    try {
      if (canIUse('SystemCapability.Location.Location.Core')) {
        geoLocationManager.off('locationChange');
      }
    } catch (error) {
      const err = error as BusinessError;
      hilog.warn(DOMAIN, TAG, '停止定位异常 code=%{public}d msg=%{public}s', err.code, err.message);
    }
    this.tracking = false;
    this.listener = undefined;
    this.lastGeocodePoint = null;
  }

  private handleLocation(location: geoLocationManager.Location): void {
    const now = Date.now();
    this.snapshot = {
      latitude: location.latitude,
      longitude: location.longitude,
      speedKmh: mpsToKmh(location.speed),
      roadName: this.snapshot.roadName,
      timestamp: now
    };
    if (this.enableReverseGeocode && !this.geocodeInFlight &&
      shouldReverseGeocode(this.lastGeocodePoint, location.latitude, location.longitude, now)) {
      this.lastGeocodePoint = { latitude: location.latitude, longitude: location.longitude, timestamp: now };
      this.resolveRoadName(location.latitude, location.longitude);
    }
    if (this.listener) {
      this.listener(this.getCurrentSnapshot());
    }
  }

  private async resolveRoadName(latitude: number, longitude: number): Promise<void> {
    this.geocodeInFlight = true;
    try {
      if (
        !canIUse('SystemCapability.Location.Location.Core') ||
        !canIUse('SystemCapability.Location.Location.Geocoder')
      ) {
        return;
      }
      const request: geoLocationManager.ReverseGeoCodeRequest = {
        latitude: latitude,
        longitude: longitude,
        maxItems: 1,
        locale: 'zh'
      };
      const addresses = await geoLocationManager.getAddressesFromLocation(request);
      if (addresses.length > 0) {
        const road = addresses[0].roadName ?? '';
        if (road.length > 0) {
          this.snapshot.roadName = road;
        }
      }
    } catch (error) {
      const err = error as BusinessError;
      hilog.warn(DOMAIN, TAG, '逆地理编码失败 code=%{public}d', err.code);
    } finally {
      this.geocodeInFlight = false;
    }
  }
}
