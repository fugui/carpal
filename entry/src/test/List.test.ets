import companionTrackerTest from './CompanionTracker.test';
import licensePlateParserTest from './LicensePlateParser.test';
import ocrAndTrackerTest from './OcrAndTracker.test';
import vehicleProfileMergerTest from './VehicleProfileMerger.test';
import visionPostProcessTest from './VisionPostProcess.test';

export default function testsuite(): void {
  companionTrackerTest();
  licensePlateParserTest();
  ocrAndTrackerTest();
  vehicleProfileMergerTest();
  visionPostProcessTest();
}
