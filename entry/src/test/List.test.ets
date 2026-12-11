import licensePlateParserTest from './LicensePlateParser.test';
import visionPostProcessTest from './VisionPostProcess.test';

export default function testsuite(): void {
  licensePlateParserTest();
  visionPostProcessTest();
}
