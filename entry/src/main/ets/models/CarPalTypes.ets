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

/** 检测模型输出类别 Schema（支持通用 COCO 与各类车辆+车牌联合模型） */
export enum ModelClassSchema {
  COCO_80 = 'COCO_80',
  JOINT_2 = 'JOINT_2',
  JOINT_5 = 'JOINT_5',
  PLATE_1 = 'PLATE_1'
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

/** 统一视频帧源类型 */
export type VideoSourceType = 'LIVE_CAMERA' | 'VIDEO_FILE' | 'USB_UVC';

/** 本地录像回放运行模式 */
export type VideoPlaybackMode = 'REALTIME_DEBUG' | 'FAST_SCAN';

/** 相机连接设备偏好（预留外置 USB/UVC 扩展） */
export type CameraConnectionPreference = 'BUILT_IN' | 'USB_PLUGIN';

/** 内部统一错误码（对应 docs/03-api/01-module-contracts.md） */
export enum CarPalErrorCode {
  ERR_CAMERA_PERMISSION_DENIED = 1001,
  ERR_CAMERA_SESSION_FAILED = 1002,
  ERR_VIDEO_FILE_UNSUPPORTED = 1003,
  ERR_MODEL_LOAD_FAILED = 2001,
  ERR_OCR_UNAVAILABLE = 2002,
  ERR_RDB_INIT_FAILED = 3001,
  ERR_THERMAL_SUSPENDED = 4001
}

/** CarPal 业务异常基类 */
export class CarPalError extends Error {
  readonly code: CarPalErrorCode;

  constructor(code: CarPalErrorCode, message: string) {
    super(message);
    this.name = 'CarPalError';
    this.code = code;
  }
}

/** 定位与道路快照 */
export interface LocationSnapshot {
  latitude: number;
  longitude: number;
  speedKmh: number;
  roadName: string;
  timestamp: number;
}

/** 本地录像文件元数据 */
export interface VideoMetadataInfo {
  durationMs: number;
  width: number;
  height: number;
}

/** OCR 文本解析出的车辆结构化元信息 */
export interface OcrVehicleMeta {
  plateInfo?: LicensePlateInfo;
  brandModel?: string;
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
  plateBox?: BoundingBox;
  plateConfidence?: number;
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
