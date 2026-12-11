import { abilityAccessCtrl, bundleManager, common, Permissions } from '@kit.AbilityKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { hilog } from '@kit.PerformanceAnalysisKit';

const DOMAIN = 0x0001;
const TAG = 'CarPalPermission';

/** M1 动态权限申请结果 */
export interface PermissionCheckResult {
  cameraGranted: boolean;
  locationGranted: boolean;
}

const REQUIRED_PERMISSIONS: Permissions[] = [
  'ohos.permission.CAMERA',
  'ohos.permission.APPROXIMATELY_LOCATION',
  'ohos.permission.LOCATION'
];

/**
 * 检查单项权限是否已授予。
 */
async function isPermissionGranted(
  atManager: abilityAccessCtrl.AtManager,
  tokenId: number,
  permission: Permissions
): Promise<boolean> {
  try {
    const status = await atManager.checkAccessToken(tokenId, permission);
    return status === abilityAccessCtrl.GrantStatus.PERMISSION_GRANTED;
  } catch (error) {
    const err = error as BusinessError;
    hilog.warn(
      DOMAIN,
      TAG,
      '检查权限状态异常 permission=%{public}s code=%{public}d msg=%{public}s',
      permission,
      err.code,
      err.message
    );
    return false;
  }
}

/**
 * 统一申请 CarPal 所需的相机与定位权限。
 * 注意：仅在用户拒绝时返回 false，绝不崩溃或越权访问。
 */
export async function checkAndRequestPermissions(
  context: common.UIAbilityContext
): Promise<PermissionCheckResult> {
  const atManager = abilityAccessCtrl.createAtManager();
  try {
    const bundleFlags = bundleManager.BundleFlag.GET_BUNDLE_INFO_WITH_APPLICATION;
    const bundleInfo = await bundleManager.getBundleInfoForSelf(bundleFlags);
    const tokenId = bundleInfo.appInfo.accessTokenId;

    let cameraGranted = await isPermissionGranted(atManager, tokenId, 'ohos.permission.CAMERA');
    let approxGranted = await isPermissionGranted(
      atManager,
      tokenId,
      'ohos.permission.APPROXIMATELY_LOCATION'
    );
    let fineGranted = await isPermissionGranted(atManager, tokenId, 'ohos.permission.LOCATION');

    if (!cameraGranted || !approxGranted || !fineGranted) {
      const result = await atManager.requestPermissionsFromUser(context, REQUIRED_PERMISSIONS);
      const authResults = result.authResults;
      const permissions = result.permissions;
      for (let i = 0; i < permissions.length; i++) {
        const granted = authResults[i] === 0;
        if (permissions[i] === 'ohos.permission.CAMERA') {
          cameraGranted = granted;
        } else if (permissions[i] === 'ohos.permission.APPROXIMATELY_LOCATION') {
          approxGranted = granted;
        } else if (permissions[i] === 'ohos.permission.LOCATION') {
          fineGranted = granted;
        }
      }
    }

    return {
      cameraGranted: cameraGranted,
      locationGranted: approxGranted || fineGranted
    };
  } catch (error) {
    const err = error as BusinessError;
    hilog.error(DOMAIN, TAG, '申请权限失败 code=%{public}d msg=%{public}s', err.code, err.message);
    return {
      cameraGranted: false,
      locationGranted: false
    };
  }
}
