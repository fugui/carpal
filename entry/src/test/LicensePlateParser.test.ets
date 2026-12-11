import { describe, it, expect } from '@ohos/hypium';
import { PlateType } from '../main/ets/models/CarPalTypes';
import {
  levenshteinDistance,
  normalizeOcrText,
  parseLicensePlate
} from '../main/ets/utils/LicensePlateParser';

export default function licensePlateParserTest(): void {
  describe('LicensePlateParserTest', () => {
    it('normalize_removes_separators_and_uppercases', 0, () => {
      expect(normalizeOcrText(' 粤B·5v985 ')).assertEqual('粤B5V985');
      expect(normalizeOcrText('京A-12345')).assertEqual('京A12345');
    });

    it('parse_standard_7char_plate_successfully', 0, () => {
      const result = parseLicensePlate('粤B·5V985');
      expect(result !== null).assertTrue();
      expect(result?.plateNo).assertEqual('粤B5V985');
      expect(result?.plateType).assertEqual(PlateType.STANDARD_BLUE_YELLOW);
    });

    it('parse_new_energy_8char_plate_prioritized', 0, () => {
      const result = parseLicensePlate('沪AD12345');
      expect(result !== null).assertTrue();
      expect(result?.plateNo).assertEqual('沪AD12345');
      expect(result?.plateType).assertEqual(PlateType.NEW_ENERGY);
    });

    it('reject_invalid_chars_or_short_text', 0, () => {
      expect(parseLicensePlate('粤O12345')).assertNull();
      expect(parseLicensePlate('粤B123')).assertNull();
      expect(parseLicensePlate('一汽奥迪 Q5')).assertNull();
    });

    it('compute_levenshtein_distance_for_jitter_matching', 0, () => {
      expect(levenshteinDistance('粤B5V985', '粤B5V985')).assertEqual(0);
      expect(levenshteinDistance('粤B5V985', '粤B5V98S')).assertEqual(1);
      expect(levenshteinDistance('粤B5V985', '京A12345')).assertLarger(4);
    });

    it('parse_repairs_suffix_o_and_i_confusions_without_accepting_invalid_city_letter', 0, () => {
      const stdRepaired = parseLicensePlate('粤B·5O98I');
      expect(stdRepaired !== null).assertTrue();
      expect(stdRepaired?.plateNo).assertEqual('粤B50981');
      expect(stdRepaired?.plateType).assertEqual(PlateType.STANDARD_BLUE_YELLOW);

      const evRepaired = parseLicensePlate('沪AD123O5');
      expect(evRepaired !== null).assertTrue();
      expect(evRepaired?.plateNo).assertEqual('沪AD12305');
      expect(evRepaired?.plateType).assertEqual(PlateType.NEW_ENERGY);

      const noisyBrackets = parseLicensePlate('[京A/12345]');
      expect(noisyBrackets !== null).assertTrue();
      expect(noisyBrackets?.plateNo).assertEqual('京A12345');

      expect(parseLicensePlate('粤O12345')).assertNull();
    });

    it('parse_handles_fullwidth_traditional_and_confused_province_prefixes', 0, () => {
      const fullWidth = parseLicensePlate('粤Ｂ·９６７ＭＦ');
      expect(fullWidth !== null).assertTrue();
      expect(fullWidth?.plateNo).assertEqual('粤B967MF');

      const tradGuangdong = parseLicensePlate('粵B967MF');
      expect(tradGuangdong !== null).assertTrue();
      expect(tradGuangdong?.plateNo).assertEqual('粤B967MF');

      const confusedAo = parseLicensePlate('奥B967MF');
      expect(confusedAo !== null).assertTrue();
      expect(confusedAo?.plateNo).assertEqual('粤B967MF');

      const confusedLu = parseLicensePlate('泸AD12345');
      expect(confusedLu !== null).assertTrue();
      expect(confusedLu?.plateNo).assertEqual('沪AD12345');
      expect(confusedLu?.plateType).assertEqual(PlateType.NEW_ENERGY);

      const eightToB = parseLicensePlate('粤8967MF');
      expect(eightToB !== null).assertTrue();
      expect(eightToB?.plateNo).assertEqual('粤B967MF');

      // 防止误伤奥迪车型文字
      expect(parseLicensePlate('一汽奥迪 Q5')).assertNull();
      expect(parseLicensePlate('奥迪Q5L')).assertNull();
      expect(parseLicensePlate('粤O12345')).assertNull();
    });

    it('parse_repairs_tilted_green_ev_third_d_confusion_only_when_hinted', 0, () => {
      // 无绿牌颜色提示时，不盲目改动第 3 位 C，仍匹配为 7 位普通牌
      const withoutHint = parseLicensePlate('粤BCV0678', false);
      expect(withoutHint !== null).assertTrue();
      expect(withoutHint?.plateNo).assertEqual('粤BCV067');
      expect(withoutHint?.plateType).assertEqual(PlateType.STANDARD_BLUE_YELLOW);

      // 命中绿牌颜色强提示时，定向修复第 3 位 C/0/O/Q -> D，还原 8 位新能源绿牌
      const withHint = parseLicensePlate('粤BCV0678', true);
      expect(withHint !== null).assertTrue();
      expect(withHint?.plateNo).assertEqual('粤BDV0678');
      expect(withHint?.plateType).assertEqual(PlateType.NEW_ENERGY);

      // 合法 7 位普通牌即使在误触发提示时也不强行凑 8 位
      const std7WithHint = parseLicensePlate('粤BCV067', true);
      expect(std7WithHint !== null).assertTrue();
      expect(std7WithHint?.plateNo).assertEqual('粤BCV067');
      expect(std7WithHint?.plateType).assertEqual(PlateType.STANDARD_BLUE_YELLOW);
    });
  });
}
