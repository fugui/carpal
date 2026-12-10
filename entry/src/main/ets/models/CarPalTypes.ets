/**
 * CarPal 核心领域数据类型定义。
 * 对应关系型数据库结构与视觉流水线契约，详见 docs/02-design/ 与 docs/03-api/。
 */

/** 支持识别的车辆类别（对应 COCO / 自定义训练模型标签子集） */
export enum VehicleCategory {
  CAR = 'car',
  BUS = 'bus',
  TRUCK = 'truck',
  MOTORCYCLE = 'motorcycle',
  LICENSE_PLATE = 'license_plate'
}

/** 车牌类型枚举 */
export enum PlateType {
  STANDARD_BLUE_YELLOW = 'standard',
  NEW_ENERGY = 'new_energy',
  UNKNOWN = 'unknown'
}

/** 车载温控自适应策略等级 */
export enum ThermalPolicyState {
  NORMAL = 'NORMAL',
  WARM_THROTTLED = 'WARM_THROTTLED',
  HOT_SUSPENDED = 'HOT_SUSPENDED'
}

/** 归一化或像素级矩形边界框 */
export interface BoundingBox {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

/** 单帧目标检测与 OCR 融合结果 */
export interface DetectionResult {
  trackId: number;
  category: VehicleCategory;
  confidence: number;
  boundingBox: BoundingBox;
  plateInfo?: LicensePlateInfo;
  brandModel?: string;
  rawOcrTexts: string[];
}

/** 解析后的标准车牌信息 */
export interface LicensePlateInfo {
  plateNo: string;
  plateType: PlateType;
  confidence: number;
}

/** 行程表记录（对应 trips 表） */
export interface TripRecord {
  tripId: string;
  startTime: number;
  endTime: number;
  startRoad: string;
  endRoad: string;
}

/** 车辆历史档案（对应 vehicles 表） */
export interface VehicleProfile {
  plateNo: string;
  vehicleType: VehicleCategory;
  brandModel: string;
  firstSeenAt: number;
  lastSeenAt: number;
  encounterCount: number;
  isFavorite: boolean;
  note: string;
}

/** 单次行程中的同行明细（对应 encounters 表） */
export interface EncounterRecord {
  id: number;
  tripId: string;
  plateNo: string;
  brandModel: string;
  firstSeenAt: number;
  lastSeenAt: number;
  durationSec: number;
  roadName: string;
  latitude: number;
  longitude: number;
  snapshotPath: string;
}
