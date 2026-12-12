import { preferences } from '@kit.ArkData';
import { common } from '@kit.AbilityKit';

const PREF_NAME = 'carpal_settings';
const KEY_SNAPSHOT_ENABLED = 'snapshot_enabled';

/** 本地偏好设置（隐私开关等），仅存于应用沙箱 */
export class SettingsStore {
  private pref: preferences.Preferences | undefined = undefined;

  async init(context: common.Context): Promise<void> {
    this.pref = await preferences.getPreferences(context, PREF_NAME);
  }

  /** 是否保存抓拍缩略图，默认 true；“仅存车牌不存图”即为 false */
  async getSnapshotEnabled(): Promise<boolean> {
    if (!this.pref) {
      return true;
    }
    return (await this.pref.get(KEY_SNAPSHOT_ENABLED, true)) as boolean;
  }

  async setSnapshotEnabled(enabled: boolean): Promise<void> {
    if (!this.pref) {
      return;
    }
    await this.pref.put(KEY_SNAPSHOT_ENABLED, enabled);
    await this.pref.flush();
  }
}
