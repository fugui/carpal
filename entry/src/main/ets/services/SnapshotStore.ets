import { common } from '@kit.AbilityKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { image } from '@kit.ImageKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { BoundingBox } from '../models/CarPalTypes';
import {
  cropAndDownscaleBgra,
  CroppedBgra,
  planSnapshotEviction,
  SnapshotFileInfo
} from '../utils/SnapshotUtils';

const DOMAIN = 0x0001;
const TAG = 'CarPalSnapshot';
const SNAPSHOT_DIR = 'snapshots';
const MAX_SIDE_PX = 480;
const JPEG_QUALITY = 70;
const MAX_AGE_DAYS = 30;
const MAX_COUNT = 500;

/**
 * 抓拍缩略图存储：每次同行会话 1 张低清车辆局部图，位于应用沙箱，仅本机可见。
 * 默认开启；“仅存车牌不存图”隐私开关关闭时不落盘。
 */
export class SnapshotStore {
  private readonly rootDir: string;
  private enabled: boolean = true;

  constructor(context: common.Context) {
    this.rootDir = `${context.filesDir}/${SNAPSHOT_DIR}`;
  }

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  /** 同步裁剪（体积小，≤480px），随后可异步编码保存 */
  crop(bgra: Uint8Array, frameW: number, frameH: number, box: BoundingBox): CroppedBgra | null {
    if (!this.enabled) {
      return null;
    }
    return cropAndDownscaleBgra(bgra, frameW, frameH, box, MAX_SIDE_PX);
  }

  /** 将裁剪结果编码为 JPEG 落盘，成功返回路径，失败返回空串 */
  async save(cropped: CroppedBgra, tripId: string, plateNo: string, firstSeenAt: number): Promise<string> {
    let pixelMap: image.PixelMap | undefined = undefined;
    let packer: image.ImagePacker | undefined = undefined;
    try {
      const tripDir = `${this.rootDir}/${tripId}`;
      this.ensureDir(this.rootDir);
      this.ensureDir(tripDir);
      const buffer = cropped.pixels.buffer.slice(
        cropped.pixels.byteOffset,
        cropped.pixels.byteOffset + cropped.width * cropped.height * 4
      );
      pixelMap = await image.createPixelMap(buffer, {
        editable: false,
        srcPixelFormat: image.PixelMapFormat.BGRA_8888,
        pixelFormat: image.PixelMapFormat.BGRA_8888,
        size: { width: cropped.width, height: cropped.height }
      });
      packer = image.createImagePacker();
      const data = await packer.packToData(pixelMap, { format: 'image/jpeg', quality: JPEG_QUALITY });
      const path = `${tripDir}/${plateNo}_${firstSeenAt}.jpg`;
      const file = fs.openSync(path, fs.OpenMode.READ_WRITE | fs.OpenMode.CREATE | fs.OpenMode.TRUNC);
      try {
        fs.writeSync(file.fd, data);
      } finally {
        fs.closeSync(file);
      }
      return path;
    } catch (err) {
      hilog.warn(DOMAIN, TAG, '保存缩略图失败: %{public}s', (err as Error).message);
      return '';
    } finally {
      if (pixelMap) {
        pixelMap.release();
      }
      if (packer) {
        packer.release();
      }
    }
  }

  /** 按 30 天 / 500 张策略淘汰旧缩略图，返回删除数量 */
  evictOldSnapshots(now: number): number {
    try {
      if (!fs.accessSync(this.rootDir)) {
        return 0;
      }
      const files: SnapshotFileInfo[] = [];
      const tripDirs = fs.listFileSync(this.rootDir);
      for (let i = 0; i < tripDirs.length; i++) {
        const dir = `${this.rootDir}/${tripDirs[i]}`;
        const names = fs.listFileSync(dir);
        for (let j = 0; j < names.length; j++) {
          const path = `${dir}/${names[j]}`;
          const stat = fs.statSync(path);
          files.push({ path: path, modifiedAt: stat.mtime * 1000 });
        }
      }
      const plan = planSnapshotEviction(files, now, MAX_AGE_DAYS, MAX_COUNT);
      for (let i = 0; i < plan.length; i++) {
        fs.unlinkSync(plan[i]);
      }
      return plan.length;
    } catch (err) {
      hilog.warn(DOMAIN, TAG, '淘汰缩略图失败: %{public}s', (err as Error).message);
      return 0;
    }
  }

  /** 一键清空全部缩略图 */
  clearAll(): void {
    try {
      if (fs.accessSync(this.rootDir)) {
        fs.rmdirSync(this.rootDir);
      }
    } catch (err) {
      hilog.warn(DOMAIN, TAG, '清空缩略图失败: %{public}s', (err as Error).message);
    }
  }

  private ensureDir(path: string): void {
    try {
      if (!fs.accessSync(path)) {
        fs.mkdirSync(path);
      }
    } catch (err) {
      throw err as Error;
    }
  }
}
