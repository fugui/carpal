import cameraOrientationTest from './CameraOrientation.test';
import companionTrackerTest from './CompanionTracker.test';
import licensePlateParserTest from './LicensePlateParser.test';
import locationPolicyTest from './LocationPolicy.test';
import ocrAndTrackerTest from './OcrAndTracker.test';
import snapshotUtilsTest from './SnapshotUtils.test';
import vehicleProfileMergerTest from './VehicleProfileMerger.test';
import visionPostProcessTest from './VisionPostProcess.test';

export default function testsuite(): void {
  cameraOrientationTest();
  companionTrackerTest();
  licensePlateParserTest();
  locationPolicyTest();
  ocrAndTrackerTest();
  snapshotUtilsTest();
  vehicleProfileMergerTest();
  visionPostProcessTest();
}
