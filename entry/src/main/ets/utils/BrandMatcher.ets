import { normalizeOcrText, parseLicensePlate } from './LicensePlateParser';

/** 品牌关键词匹配规则 */
export interface BrandRule {
  keyword: string;
  normalizedName: string;
}

/**
 * 内置常见车尾品牌与热门车型词典。
 * 按关键词长度优先匹配，避免短词抢占复合词（如“一汽奥迪”优先于“奥迪”）。
 */
const BRAND_RULES: BrandRule[] = [
  { keyword: 'BYD', normalizedName: '比亚迪' },
  { keyword: '比亚迪', normalizedName: '比亚迪' },
  { keyword: 'BUILDYOURDREAMS', normalizedName: '比亚迪' },
  { keyword: 'TESLA', normalizedName: '特斯拉' },
  { keyword: 'MODELY', normalizedName: 'Model Y' },
  { keyword: 'MODEL3', normalizedName: 'Model 3' },
  { keyword: 'MODELS', normalizedName: 'Model S' },
  { keyword: 'MODELX', normalizedName: 'Model X' },
  { keyword: '特斯拉', normalizedName: '特斯拉' },
  { keyword: '理想', normalizedName: '理想' },
  { keyword: 'LIAUTO', normalizedName: '理想' },
  { keyword: '蔚来', normalizedName: '蔚来' },
  { keyword: 'NIO', normalizedName: '蔚来' },
  { keyword: '小鹏', normalizedName: '小鹏' },
  { keyword: 'XPENG', normalizedName: '小鹏' },
  { keyword: '问界', normalizedName: '问界' },
  { keyword: 'AITO', normalizedName: '问界 AITO' },
  { keyword: '极氪', normalizedName: '极氪' },
  { keyword: 'ZEEKR', normalizedName: '极氪' },
  { keyword: '小米', normalizedName: '小米汽车' },
  { keyword: 'SU7', normalizedName: '小米 SU7' },
  { keyword: '一汽奥迪', normalizedName: '一汽奥迪' },
  { keyword: '上汽奥迪', normalizedName: '上汽奥迪' },
  { keyword: 'AUDI', normalizedName: '奥迪' },
  { keyword: '奥迪', normalizedName: '奥迪' },
  { keyword: '一汽大众', normalizedName: '一汽大众' },
  { keyword: '上汽大众', normalizedName: '上汽大众' },
  { keyword: '大众', normalizedName: '大众' },
  { keyword: 'VOLKSWAGEN', normalizedName: '大众' },
  { keyword: '华晨宝马', normalizedName: '华晨宝马' },
  { keyword: '宝马', normalizedName: '宝马' },
  { keyword: 'BMW', normalizedName: '宝马' },
  { keyword: '北京奔驰', normalizedName: '北京奔驰' },
  { keyword: '奔驰', normalizedName: '奔驰' },
  { keyword: 'BENZ', normalizedName: '奔驰' },
  { keyword: '一汽丰田', normalizedName: '一汽丰田' },
  { keyword: '广汽丰田', normalizedName: '广汽丰田' },
  { keyword: '丰田', normalizedName: '丰田' },
  { keyword: 'TOYOTA', normalizedName: '丰田' },
  { keyword: '广汽本田', normalizedName: '广汽本田' },
  { keyword: '东风本田', normalizedName: '东风本田' },
  { keyword: '本田', normalizedName: '本田' },
  { keyword: 'HONDA', normalizedName: '本田' },
  { keyword: '东风日产', normalizedName: '东风日产' },
  { keyword: '日产', normalizedName: '日产' },
  { keyword: 'NISSAN', normalizedName: '日产' },
  { keyword: '吉利', normalizedName: '吉利' },
  { keyword: 'GEELY', normalizedName: '吉利' },
  { keyword: '长安', normalizedName: '长安' },
  { keyword: 'CHANGAN', normalizedName: '长安' },
  { keyword: '奇瑞', normalizedName: '奇瑞' },
  { keyword: 'CHERY', normalizedName: '奇瑞' },
  { keyword: '哈弗', normalizedName: '哈弗' },
  { keyword: 'HAVAL', normalizedName: '哈弗' },
  { keyword: '坦克', normalizedName: '坦克' },
  { keyword: 'TANK', normalizedName: '坦克' },
  { keyword: '领克', normalizedName: '领克' },
  { keyword: 'LYNKCO', normalizedName: '领克' },
  { keyword: '深蓝', normalizedName: '深蓝' },
  { keyword: 'DEEPAL', normalizedName: '深蓝' },
  { keyword: '零跑', normalizedName: '零跑' },
  { keyword: 'LEAPMOTOR', normalizedName: '零跑' },
  { keyword: '腾势', normalizedName: '腾势' },
  { keyword: 'DENZA', normalizedName: '腾势' },
  { keyword: '阿维塔', normalizedName: '阿维塔' },
  { keyword: 'AVATR', normalizedName: '阿维塔' },
  { keyword: '岚图', normalizedName: '岚图' },
  { keyword: 'VOYAH', normalizedName: '岚图' },
  { keyword: '沃尔沃', normalizedName: '沃尔沃' },
  { keyword: 'VOLVO', normalizedName: '沃尔沃' },
  { keyword: '别克', normalizedName: '别克' },
  { keyword: 'BUICK', normalizedName: '别克' },
  { keyword: '保时捷', normalizedName: '保时捷' },
  { keyword: 'PORSCHE', normalizedName: '保时捷' },
  { keyword: '凯迪拉克', normalizedName: '凯迪拉克' },
  { keyword: 'CADILLAC', normalizedName: '凯迪拉克' },
  { keyword: '雷克萨斯', normalizedName: '雷克萨斯' },
  { keyword: 'LEXUS', normalizedName: '雷克萨斯' },
  { keyword: '福特', normalizedName: '福特' },
  { keyword: 'FORD', normalizedName: '福特' }
];

const SORTED_BRAND_RULES: BrandRule[] = BRAND_RULES.slice().sort(
  (a: BrandRule, b: BrandRule) => b.keyword.length - a.keyword.length
);

/**
 * 从 OCR 文本行中匹配常见汽车品牌或车系字样。
 * 若整行文本本身包含合法车牌，会先剔除已识别车牌片段，避免车牌字母误匹配英文品牌缩写。
 */
export function matchBrandModel(lines: string[]): string | undefined {
  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i];
    if (!rawLine || rawLine.trim().length === 0) {
      continue;
    }

    let normalized = normalizeOcrText(rawLine);
    const plateInfo = parseLicensePlate(normalized);
    if (plateInfo) {
      normalized = normalized.replace(plateInfo.plateNo, '');
    }
    if (normalized.length < 2) {
      continue;
    }

    for (let j = 0; j < SORTED_BRAND_RULES.length; j++) {
      const rule = SORTED_BRAND_RULES[j];
      if (normalized.indexOf(rule.keyword) >= 0) {
        return rule.normalizedName;
      }
    }
  }
  return undefined;
}
