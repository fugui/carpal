import licensePlateParserTest from './LicensePlateParser.test';
import ocrAndTrackerTest from './OcrAndTracker.test';
import visionPostProcessTest from './VisionPostProcess.test';

export default function testsuite(): void {
  licensePlateParserTest();
  ocrAndTrackerTest();
  visionPostProcessTest();
}
