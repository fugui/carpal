import { LicensePlateInfo, PlateType } from '../models/CarPalTypes';

/** 中国内地省级行政区车牌简称白名单 */
const PROVINCE_PREFIXES = '京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼';

/** 普通蓝/黄牌 7 位正则（不含易混淆字母 I / O） */
const STANDARD_PLATE_REGEX = new RegExp(
  `([${PROVINCE_PREFIXES}][A-HJ-NP-Z][A-HJ-NP-Z0-9]{5})`
);

/** 新能源绿牌 8 位正则（小型车 D/F 在第 3 位，大型车 D/F 在末位） */
const NEW_ENERGY_PLATE_REGEX = new RegExp(
  `([${PROVINCE_PREFIXES}][A-HJ-NP-Z](?:[DF][A-HJ-NP-Z0-9]{5}|[A-HJ-NP-Z0-9]{5}[DF]))`
);

/**
 * 清洗 OCR 原始文本：转大写，去除空格、点号、横杠等常见分隔噪声。
 */
export function normalizeOcrText(rawText: string): string {
  if (!rawText) {
    return '';
  }
  return rawText
    .toUpperCase()
    .replace(/[\s·•.\-_:：|｜]/g, '')
    .trim();
}

/**
 * 从单条或多条 OCR 识别文本中提取合法的中国内地车牌号。
 * 优先匹配 8 位新能源车牌，避免被 7 位普通规则截断。
 */
export function parseLicensePlate(rawText: string): LicensePlateInfo | null {
  const cleaned = normalizeOcrText(rawText);
  if (cleaned.length < 7) {
    return null;
  }

  const newEnergyMatch = cleaned.match(NEW_ENERGY_PLATE_REGEX);
  if (newEnergyMatch && newEnergyMatch[1]) {
    return {
      plateNo: newEnergyMatch[1],
      plateType: PlateType.NEW_ENERGY,
      confidence: 0.9
    };
  }

  const standardMatch = cleaned.match(STANDARD_PLATE_REGEX);
  if (standardMatch && standardMatch[1]) {
    return {
      plateNo: standardMatch[1],
      plateType: PlateType.STANDARD_BLUE_YELLOW,
      confidence: 0.85
    };
  }

  return null;
}

/**
 * 计算两个字符串之间的 Levenshtein 编辑距离，用于单帧 OCR 抖动容错归并。
 */
export function levenshteinDistance(a: string, b: string): number {
  const lenA = a.length;
  const lenB = b.length;
  if (lenA === 0) {
    return lenB;
  }
  if (lenB === 0) {
    return lenA;
  }

  const prev: number[] = [];
  for (let j = 0; j <= lenB; j++) {
    prev.push(j);
  }

  for (let i = 1; i <= lenA; i++) {
    let currPrev = i;
    for (let j = 1; j <= lenB; j++) {
      const cost = a.charAt(i - 1) === b.charAt(j - 1) ? 0 : 1;
      const nextVal = Math.min(
        prev[j] + 1,
        currPrev + 1,
        prev[j - 1] + cost
      );
      prev[j - 1] = currPrev;
      currPrev = nextVal;
    }
    prev[lenB] = currPrev;
  }

  return prev[lenB];
}
