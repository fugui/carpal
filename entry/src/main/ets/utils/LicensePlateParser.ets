import { LicensePlateInfo, PlateType } from '../models/CarPalTypes';

/** 中国内地省级行政区车牌简称白名单 */
const PROVINCE_PREFIXES = '京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼';

/** 繁体及极高频 OCR 形近误识省份前缀（仅当后续满足车牌号格式时替换） */
const TRADITIONAL_OR_CONFUSED_PROVINCES = '粵滬蘇魯閩晉瓊陝遼雲贛寧貴奥泸';

/** 普通蓝/黄牌 7 位正则（不含易混淆字母 I / O） */
const STANDARD_PLATE_REGEX = new RegExp(
  `([${PROVINCE_PREFIXES}][A-HJ-NP-Z][A-HJ-NP-Z0-9]{5})`
);

/** 新能源绿牌 8 位正则（小型车 D/F 在第 3 位，大型车 D/F 在末位） */
const NEW_ENERGY_PLATE_REGEX = new RegExp(
  `([${PROVINCE_PREFIXES}][A-HJ-NP-Z](?:[DF][A-HJ-NP-Z0-9]{5}|[A-HJ-NP-Z0-9]{5}[DF]))`
);

/** 合法车牌前缀 + 含 O/I 易混淆字符的 5~6 位后缀 */
const PLATE_SUFFIX_REPAIR_REGEX = new RegExp(
  `([${PROVINCE_PREFIXES}][A-HJ-NP-Z])([A-Z0-9]{5,6})`,
  'g'
);

/** 繁体/形近省份字 + 合法6~7位发牌序列 */
const PROVINCE_REPAIR_REGEX = new RegExp(
  `([${TRADITIONAL_OR_CONFUSED_PROVINCES}])([A-HJ-NP-Z][A-Z0-9]{5,6})`,
  'g'
);

/** 发牌机关第2位数字 8 误识为 B 兜底正则（仅在常规与后缀修复均失败后启用） */
const CITY_8_TO_B_REGEX = new RegExp(
  `([${PROVINCE_PREFIXES}])8([A-Z0-9]{5,6})`,
  'g'
);

/** 绿牌颜色强提示下：第3位新能源标识 D 常被斜视 OCR 误识为 C/0/O/Q 的 8 位正则 */
const GREEN_EV_THIRD_D_REGEX = new RegExp(
  `([${PROVINCE_PREFIXES}][A-HJ-NP-Z])[C0OQ]([A-HJ-NP-Z0-9]{5})`
);

function buildProvinceCorrectionMap(): Map<string, string> {
  const map = new Map<string, string>();
  map.set('粵', '粤');
  map.set('滬', '沪');
  map.set('蘇', '苏');
  map.set('魯', '鲁');
  map.set('閩', '闽');
  map.set('晉', '晋');
  map.set('瓊', '琼');
  map.set('陝', '陕');
  map.set('遼', '辽');
  map.set('雲', '云');
  map.set('贛', '赣');
  map.set('寧', '宁');
  map.set('貴', '贵');
  map.set('奥', '粤');
  map.set('泸', '沪');
  return map;
}

const PROVINCE_CORRECTION_MAP: Map<string, string> = buildProvinceCorrectionMap();

function toHalfWidthAscii(text: string): string {
  let out = '';
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code >= 0xff01 && code <= 0xff5e) {
      out += String.fromCharCode(code - 0xfee0);
    } else if (code === 0x3000) {
      out += ' ';
    } else {
      out += text.charAt(i);
    }
  }
  return out;
}

/**
 * 清洗 OCR 原始文本：全角转半角、转大写，去除空格、点号、横杠、括号等常见分隔噪声。
 */
export function normalizeOcrText(rawText: string): string {
  if (!rawText) {
    return '';
  }
  return toHalfWidthAscii(rawText)
    .toUpperCase()
    .replace(/[\s·•・。.\-_—:：|｜,/\\\[\]()（）【】「」'"`;~*#+!！]/g, '')
    .trim();
}

function matchPlateDirect(
  candidate: string,
  newEnergyConfidence: number,
  standardConfidence: number
): LicensePlateInfo | null {
  const newEnergyMatch = candidate.match(NEW_ENERGY_PLATE_REGEX);
  if (newEnergyMatch && newEnergyMatch[1]) {
    return {
      plateNo: newEnergyMatch[1],
      plateType: PlateType.NEW_ENERGY,
      confidence: newEnergyConfidence
    };
  }

  const standardMatch = candidate.match(STANDARD_PLATE_REGEX);
  if (standardMatch && standardMatch[1]) {
    return {
      plateNo: standardMatch[1],
      plateType: PlateType.STANDARD_BLUE_YELLOW,
      confidence: standardConfidence
    };
  }

  return null;
}

/**
 * 仅对合法前缀（[省份][A-HJ-NP-Z]）之后的序列纠正 OCR 常见的 O->0 / I->1 误识，
 * 严禁修改第 2 位发牌机关字母。
 */
function repairPlateSuffixConfusions(cleaned: string): string {
  return cleaned.replace(
    PLATE_SUFFIX_REPAIR_REGEX,
    (_full: string, prefix: string, suffix: string): string => {
      const fixedSuffix = suffix.replace(/O/g, '0').replace(/I/g, '1');
      return `${prefix}${fixedSuffix}`;
    }
  );
}

/**
 * 仅对紧随合法发牌机关序列之前的繁体或形近误识省份简称进行纠正。
 */
function repairProvincePrefixConfusions(cleaned: string): string {
  return cleaned.replace(
    PROVINCE_REPAIR_REGEX,
    (_full: string, prov: string, rest: string): string => {
      const mapped = PROVINCE_CORRECTION_MAP.get(prov) ?? prov;
      return `${mapped}${rest}`;
    }
  );
}

/**
 * 仅当常规解析和后缀修复均未命中时，对第2位发牌机关数字 `8` 误识为 `B` 做兜底尝试。
 */
function repairCityEightConfusion(cleaned: string): string {
  return cleaned.replace(
    CITY_8_TO_B_REGEX,
    (_full: string, prov: string, suffix: string): string => `${prov}B${suffix}`
  );
}

function matchGreenEvWithThirdDHint(candidate: string): LicensePlateInfo | null {
  const m = candidate.match(GREEN_EV_THIRD_D_REGEX);
  if (m && m[1] && m[2]) {
    return {
      plateNo: `${m[1]}D${m[2]}`,
      plateType: PlateType.NEW_ENERGY,
      confidence: 0.78
    };
  }
  return null;
}

/**
 * 从单条或多条 OCR 识别文本中提取合法的中国内地车牌号。
 * 优先匹配 8 位新能源车牌，避免被 7 位普通规则截断；
 * 当传入绿牌颜色强提示（preferNewEnergy=true）且常规新能源未命中时，
 * 优先修复倾斜绿牌第 3 位 D->C/0/O/Q 误识，防止被截断成 7 位蓝牌。
 */
export function parseLicensePlate(
  rawText: string,
  preferNewEnergy: boolean = false
): LicensePlateInfo | null {
  const cleaned = normalizeOcrText(rawText);
  if (cleaned.length < 7) {
    return null;
  }

  if (preferNewEnergy) {
    const evDirect = cleaned.match(NEW_ENERGY_PLATE_REGEX);
    if (evDirect && evDirect[1]) {
      return {
        plateNo: evDirect[1],
        plateType: PlateType.NEW_ENERGY,
        confidence: 0.9
      };
    }
    const evRepairedSuffix = repairPlateSuffixConfusions(cleaned);
    const evSuffixMatch = evRepairedSuffix.match(NEW_ENERGY_PLATE_REGEX);
    if (evSuffixMatch && evSuffixMatch[1]) {
      return {
        plateNo: evSuffixMatch[1],
        plateType: PlateType.NEW_ENERGY,
        confidence: 0.85
      };
    }
    const evRepairedProv = repairPlateSuffixConfusions(repairProvincePrefixConfusions(cleaned));
    const evProvMatch = evRepairedProv.match(NEW_ENERGY_PLATE_REGEX);
    if (evProvMatch && evProvMatch[1]) {
      return {
        plateNo: evProvMatch[1],
        plateType: PlateType.NEW_ENERGY,
        confidence: 0.82
      };
    }
    const evHintDirect = matchGreenEvWithThirdDHint(evRepairedProv);
    if (evHintDirect) {
      return evHintDirect;
    }
    const evHintCity = matchGreenEvWithThirdDHint(
      repairPlateSuffixConfusions(repairCityEightConfusion(repairProvincePrefixConfusions(cleaned)))
    );
    if (evHintCity) {
      return evHintCity;
    }
  }

  const direct = matchPlateDirect(cleaned, 0.9, 0.85);
  if (direct) {
    return direct;
  }

  const repairedSuffix = repairPlateSuffixConfusions(cleaned);
  if (repairedSuffix !== cleaned) {
    const matchedAfterSuffix = matchPlateDirect(repairedSuffix, 0.85, 0.8);
    if (matchedAfterSuffix) {
      return matchedAfterSuffix;
    }
  }

  const repairedProvince = repairProvincePrefixConfusions(cleaned);
  if (repairedProvince !== cleaned) {
    const provDirect = matchPlateDirect(repairedProvince, 0.85, 0.8);
    if (provDirect) {
      return provDirect;
    }
    const provAndSuffix = repairPlateSuffixConfusions(repairedProvince);
    const matchedBoth = matchPlateDirect(provAndSuffix, 0.82, 0.78);
    if (matchedBoth) {
      return matchedBoth;
    }
  }

  const cityRepaired = repairCityEightConfusion(repairedProvince);
  if (cityRepaired !== repairedProvince) {
    const citySuffixRepaired = repairPlateSuffixConfusions(cityRepaired);
    return matchPlateDirect(citySuffixRepaired, 0.78, 0.75);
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
