import roadVisionTest from './RoadVision.test';
import cameraLifecycleTest from './CameraLifecycle.test';
import cameraOrientationTest from './CameraOrientation.test';
import companionTrackerTest from './CompanionTracker.test';
import jointDetectionTest from './JointDetection.test';
import licensePlateParserTest from './LicensePlateParser.test';
import locationPolicyTest from './LocationPolicy.test';
import ocrAndTrackerTest from './OcrAndTracker.test';
import snapshotUtilsTest from './SnapshotUtils.test';
import vehicleProfileMergerTest from './VehicleProfileMerger.test';
import visionPostProcessTest from './VisionPostProcess.test';

export default function testsuite(): void {
  roadVisionTest();
  cameraLifecycleTest();
  cameraOrientationTest();
  companionTrackerTest();
  jointDetectionTest();
  licensePlateParserTest();
  locationPolicyTest();
  ocrAndTrackerTest();
  snapshotUtilsTest();
  vehicleProfileMergerTest();
  visionPostProcessTest();
}
