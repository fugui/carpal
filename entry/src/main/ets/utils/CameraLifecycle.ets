import { VideoSourceType } from '../models/CarPalTypes';

/** 返回允许采集的预览目标，空串表示必须停流。 */
export function cameraTarget(visible: boolean, wanted: boolean, granted: boolean,
  source: VideoSourceType, surfaceId: string): string {
  return visible && wanted && granted && source === 'LIVE_CAMERA' ? surfaceId : '';
}

/** 启停串行化。过期的启动可以跳过，隐藏时的停流即使复用原 Surface 也必须执行。 */
export class CameraLifecycle {
  private activeSurface: string = '';
  private revision: number = 0;
  private pending: Promise<void> = Promise.resolve();
  private readonly start: (id: string) => Promise<void>;
  private readonly suspend: () => Promise<void>;

  constructor(start: (id: string) => Promise<void>, suspend: () => Promise<void>) {
    this.start = start;
    this.suspend = suspend;
  }

  update(surfaceId: string): Promise<void> {
    this.revision += 1;
    const revision = this.revision;
    return this.enqueue(async () => {
      if (this.activeSurface === surfaceId || (surfaceId && revision !== this.revision)) {
        return;
      }
      if (this.activeSurface) {
        await this.suspend();
        this.activeSurface = '';
      }
      if (surfaceId && revision === this.revision) {
        await this.start(surfaceId);
        this.activeSurface = surfaceId;
      }
    });
  }

  /** 手动停止、切换录像和退出也需排在相机操作之后。 */
  enqueue(operation: () => Promise<void>): Promise<void> {
    const result = this.pending.then(operation);
    this.pending = result.catch(() => {
      // 错误由调用方处理，队列仍可接受下一次重试。
    });
    return result;
  }
}
