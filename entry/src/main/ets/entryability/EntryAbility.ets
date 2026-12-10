import { AbilityConstant, UIAbility, Want } from '@kit.AbilityKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { window } from '@kit.ArkUI';

const DOMAIN = 0x0001;
const TAG = 'CarPalEntryAbility';

/**
 * CarPal 车伴主应用入口 Ability。
 * 负责主窗口创建、加载首页并在前台行车场景下维持屏幕常亮。
 */
export default class EntryAbility extends UIAbility {
  onCreate(want: Want, launchParam: AbilityConstant.LaunchParam): void {
    hilog.info(DOMAIN, TAG, '%{public}s', 'Ability onCreate');
  }

  onDestroy(): void {
    hilog.info(DOMAIN, TAG, '%{public}s', 'Ability onDestroy');
  }

  onWindowStageCreate(windowStage: window.WindowStage): void {
    hilog.info(DOMAIN, TAG, '%{public}s', 'Ability onWindowStageCreate');

    windowStage.loadContent('pages/Index', (err) => {
      if (err.code) {
        hilog.error(DOMAIN, TAG, '加载页面失败: %{public}s', JSON.stringify(err));
        return;
      }
      // 车载前台运行时保持屏幕常亮，避免息屏中断视觉识别
      windowStage.getMainWindow().then((mainWin: window.Window) => {
        mainWin.setWindowKeepScreenOn(true).catch((keepErr: Error) => {
          hilog.warn(DOMAIN, TAG, '设置屏幕常亮失败: %{public}s', keepErr.message);
        });
      }).catch((winErr: Error) => {
        hilog.warn(DOMAIN, TAG, '获取主窗口失败: %{public}s', winErr.message);
      });
    });
  }

  onWindowStageDestroy(): void {
    hilog.info(DOMAIN, TAG, '%{public}s', 'Ability onWindowStageDestroy');
  }

  onForeground(): void {
    hilog.info(DOMAIN, TAG, '%{public}s', 'Ability onForeground');
  }

  onBackground(): void {
    hilog.info(DOMAIN, TAG, '%{public}s', 'Ability onBackground');
  }
}
