import { common } from '@kit.AbilityKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { image } from '@kit.ImageKit';
import { mindSporeLite } from '@kit.MindSporeLiteKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import {
  CarPalError,
  CarPalErrorCode,
  DetectionResult,
  ModelClassSchema
} from '../models/CarPalTypes';
import { countVehicles, filterRoadDetections } from '../utils/RoadVision';
import { associatePlatesToVehicles } from '../utils/JointDetectionUtils';
import {
  inferSchemaFromRawHeadShapes,
  inferSchemaFromSingleHeadShape,
  YoloDecodeOptions,
  YoloOutputDiagnostics
} from '../utils/YoloPostProcessor';
import { NativeDecodeResult, NativeVisionBridge } from './NativeVisionBridge';
import { IVehicleDetector } from './ServiceContracts';

const DOMAIN = 0x0001;
const TAG = 'CarPalVehicleDetector';
const DEFAULT_INPUT_SIZE = 640;

interface PredictRunResult {
  detections: DetectionResult[];
  diagnostics: YoloOutputDiagnostics;
  usedNativeDecode: boolean;
}

interface ModelMetaHint {
  modelSchema?: string;
}

/**
 * 基于 MindSpore Lite + NNRt 的端侧轻量化车辆检测器。
 * - 优先尝试 `['nnrt', 'cpu']` 调度 NPU 加速；
 * - 加载失败或运行时 NNRt 输出异常/退化时自动回退至纯 `['cpu']` 上下文保证可用性。
 */
export class VehicleDetector implements IVehicleDetector {
  private readonly context: common.Context;
  private model: mindSporeLite.Model | undefined = undefined;
  private inputWidth: number = DEFAULT_INPUT_SIZE;
  private inputHeight: number = DEFAULT_INPUT_SIZE;
  private isNhwc: boolean = false;
  private inputExpectsFp16: boolean = false;
  private modelSchema: ModelClassSchema = ModelClassSchema.COCO_80;
  private schemaFromMeta: boolean = false;
  private reusableInputBuffer: ArrayBuffer | undefined = undefined;
  private lastInputBufferBytes: number = 0;
  private lastNativeUsed: boolean = false;
  private backendLabel: string = '未加载';
  private loadedModelPath: string = '';
  private usingNnrt: boolean = false;
  private nnrtDeviceInfo: string = '';
  private nnrtFallbackReason: string = '';
  private lastDiagnosticSummary: string = '模型未初始化';

  constructor(context: common.Context, isJointModel: boolean = false) {
    this.context = context;
    this.modelSchema = isJointModel ? ModelClassSchema.JOINT_2 : ModelClassSchema.COCO_80;
  }

  isReady(): boolean {
    return this.model !== undefined;
  }

  isUsingNnrt(): boolean {
    return this.usingNnrt;
  }

  getModelSchema(): ModelClassSchema {
    return this.modelSchema;
  }

  isJointModelActive(): boolean {
    return (
      this.modelSchema === ModelClassSchema.JOINT_2 ||
      this.modelSchema === ModelClassSchema.JOINT_5 ||
      this.modelSchema === ModelClassSchema.PLATE_1
    );
  }

  isNativeAccelActive(): boolean {
    return this.lastNativeUsed || NativeVisionBridge.isNativeAvailable();
  }

  getBackendLabel(): string {
    return this.backendLabel;
  }

  getLastDiagnosticSummary(): string {
    return this.lastDiagnosticSummary;
  }

  async init(modelRawfilePath: string, preferNnrt: boolean = true): Promise<void> {
    await this.release();
    this.loadedModelPath = modelRawfilePath;
    this.nnrtFallbackReason = '';
    this.schemaFromMeta = false;
    await this.tryLoadSchemaFromMeta(modelRawfilePath);

    const modelBuffer = await this.loadModelBufferFromRawfile(modelRawfilePath);
    let loadedModel: mindSporeLite.Model | undefined = undefined;

    if (preferNnrt) {
      const nnrtContext = this.buildNnrtContext();
      if (nnrtContext) {
        try {
          loadedModel = await mindSporeLite.loadModelFromBuffer(modelBuffer, nnrtContext);
          this.backendLabel = `NNRt/${this.nnrtDeviceInfo}`;
          this.usingNnrt = true;
        } catch (nnrtError) {
          const err = nnrtError as BusinessError;
          hilog.warn(
            DOMAIN,
            TAG,
            'NNRt 加载失败，自动回退 CPU 推理 code=%{public}d msg=%{public}s',
            err.code,
            err.message
          );
          loadedModel = await this.loadCpuModelFromBuffer(modelBuffer);
          this.backendLabel = 'CPU-FP16(回退)';
          this.usingNnrt = false;
          this.nnrtFallbackReason = `load(${err.code})`;
        }
      } else {
        loadedModel = await this.loadCpuModelFromBuffer(modelBuffer);
        this.backendLabel = 'CPU-FP16(回退)';
        this.usingNnrt = false;
        this.nnrtFallbackReason = '无NNRt设备';
      }
    } else {
      loadedModel = await this.loadCpuModelFromBuffer(modelBuffer);
      this.backendLabel = 'CPU-FP16';
      this.usingNnrt = false;
    }

    this.model = loadedModel;
    this.inspectInputShape(loadedModel);
    this.lastDiagnosticSummary = `检测已就绪 (${this.backendLabel})`;
    hilog.info(
      DOMAIN,
      TAG,
      '车辆检测模型加载完成 backend=%{public}s input=%{public}dx%{public}d nhwc=%{public}s',
      this.backendLabel,
      this.inputWidth,
      this.inputHeight,
      this.isNhwc ? 'true' : 'false'
    );
  }

  async switchBackend(preferNnrt: boolean): Promise<void> {
    if (!this.loadedModelPath) {
      return;
    }
    await this.init(this.loadedModelPath, preferNnrt);
  }

  async detect(pixelMap: image.PixelMap): Promise<DetectionResult[]> {
    if (!this.model) {
      throw new CarPalError(
        CarPalErrorCode.ERR_MODEL_LOAD_FAILED,
        '检测模型尚未初始化'
      );
    }

    const imageInfo = await pixelMap.getImageInfo();
    const srcWidth = imageInfo.size.width;
    const srcHeight = imageInfo.size.height;
    if (srcWidth <= 0 || srcHeight <= 0) {
      return [];
    }

    // 使用 readPixels(PositionArea) 统一将 RGB_565/RGBA_8888/BGRA_8888 等非 YUV PixelMap 转为紧凑 BGRA_8888
    const area: image.PositionArea = {
      pixels: new ArrayBuffer(srcWidth * srcHeight * 4),
      offset: 0,
      stride: srcWidth * 4,
      region: {
        x: 0,
        y: 0,
        size: { width: srcWidth, height: srcHeight }
      }
    };
    await pixelMap.readPixels(area);
    const pixels = new Uint8Array(area.pixels);
    return await this.detectFromBgra(pixels, srcWidth, srcHeight, imageInfo.pixelFormat);
  }

  /**
   * 直接复用调用方已读取的整帧 BGRA_8888 缓冲执行车辆检测，避免流水线单帧多次 readPixels 拷贝。
   */
  async detectFromBgra(
    pixels: Uint8Array,
    srcWidth: number,
    srcHeight: number,
    pixelFormat: number = 0
  ): Promise<DetectionResult[]> {
    if (!this.model) {
      throw new CarPalError(
        CarPalErrorCode.ERR_MODEL_LOAD_FAILED,
        '检测模型尚未初始化'
      );
    }
    if (srcWidth <= 0 || srcHeight <= 0 || pixels.length < srcWidth * srcHeight * 4) {
      return [];
    }

    const prepared = NativeVisionBridge.preprocessBgraToYoloInput(
      pixels,
      srcWidth,
      srcHeight,
      this.inputWidth,
      this.inputHeight,
      true,
      this.isNhwc,
      this.inputExpectsFp16,
      this.ensureReusableInputBuffer()
    );

    let usedNativePre = prepared.usedNative;
    let runResult: PredictRunResult | undefined = undefined;
    let firstErrorReason = '';

    try {
      runResult = await this.runModelPredict(prepared.buffer, srcWidth, srcHeight);
    } catch (error) {
      const err = error as BusinessError;
      firstErrorReason = `${err.code}:${err.message}`;
      if (!this.usingNnrt) {
        if (error instanceof CarPalError) {
          throw error;
        }
        throw new Error(`模型推理失败 (${err.code}): ${err.message}`);
      }
    }

    // 若 NNRt 推理抛出异常或输出全零/NaN/越界垃圾数值，自动切换至纯 CPU 并立即重跑当前帧
    if (this.usingNnrt && (!runResult || runResult.diagnostics.isDegenerate)) {
      const reason = runResult ? runResult.diagnostics.reason : firstErrorReason;
      hilog.warn(
        DOMAIN,
        TAG,
        'NNRt 运行时推理异常或输出退化 (%{public}s)，自动切换 CPU 重新推理',
        reason
      );
      await this.fallbackToCpuOnRuntimeError(reason);
      const cpuPrepared = NativeVisionBridge.preprocessBgraToYoloInput(
        pixels,
        srcWidth,
        srcHeight,
        this.inputWidth,
        this.inputHeight,
        true,
        this.isNhwc,
        this.inputExpectsFp16,
        this.ensureReusableInputBuffer()
      );
      usedNativePre = cpuPrepared.usedNative;
      runResult = await this.runModelPredict(cpuPrepared.buffer, srcWidth, srcHeight);
    }

    if (!runResult) {
      return [];
    }

    this.lastNativeUsed = usedNativePre && runResult.usedNativeDecode;
    const diag = runResult.diagnostics;
    const kept = filterRoadDetections(runResult.detections, srcWidth, srcHeight);
    const removed = runResult.detections.length - kept.length;
    const suffix = diag.isDegenerate ? ` (${diag.reason})` : '';
    const fallbackNote = this.nnrtFallbackReason
      ? ` [回退:${this.nnrtFallbackReason}]`
      : '';
    const accelTag = this.lastNativeUsed ? '+NDK' : '';
    const schemaTag = this.isJointModelActive() ? '|联合' : '';
    this.lastDiagnosticSummary =
      `[${this.backendLabel}${accelTag}${schemaTag}] 帧${srcWidth}x${srcHeight}(fmt=${pixelFormat}) ` +
      `检出${countVehicles(kept)}车 过滤${removed}${suffix}${fallbackNote}`;

    return kept;
  }

  async release(): Promise<void> {
    this.model = undefined;
    this.usingNnrt = false;
    this.backendLabel = '未加载';
    this.reusableInputBuffer = undefined;
    this.lastInputBufferBytes = 0;
    this.lastNativeUsed = false;
  }

  private ensureReusableInputBuffer(): ArrayBuffer {
    const elemBytes = this.inputExpectsFp16 ? 2 : 4;
    const neededBytes = this.inputWidth * this.inputHeight * 3 * elemBytes;
    if (!this.reusableInputBuffer || this.lastInputBufferBytes !== neededBytes) {
      this.reusableInputBuffer = new ArrayBuffer(neededBytes);
      this.lastInputBufferBytes = neededBytes;
    }
    return this.reusableInputBuffer;
  }

  private async runModelPredict(
    inputBuffer: ArrayBuffer,
    srcWidth: number,
    srcHeight: number
  ): Promise<PredictRunResult> {
    if (!this.model) {
      throw new CarPalError(
        CarPalErrorCode.ERR_MODEL_LOAD_FAILED,
        '检测模型尚未初始化'
      );
    }

    const inputs = this.model.getInputs();
    if (!inputs || inputs.length === 0) {
      return {
        detections: [],
        diagnostics: {
          valid: false,
          isDegenerate: true,
          maxAnyScore: 0,
          maxVehicleScore: 0,
          reason: '模型输入张量为空'
        },
        usedNativeDecode: false
      };
    }

    inputs[0].setData(inputBuffer);
    const outputs = await this.model.predict(inputs);
    if (!outputs || outputs.length === 0) {
      return {
        detections: [],
        diagnostics: {
          valid: false,
          isDegenerate: true,
          maxAnyScore: 0,
          maxVehicleScore: 0,
          reason: '模型输出张量为空'
        },
        usedNativeDecode: false
      };
    }

    if (outputs.length >= 6) {
      const headBuffers: ArrayBuffer[] = [];
      const headShapes: number[][] = [];
      for (let i = 0; i < outputs.length; i++) {
        headBuffers.push(outputs[i].getData());
        headShapes.push(outputs[i].shape);
      }
      if (!this.schemaFromMeta) {
        this.modelSchema = inferSchemaFromRawHeadShapes(headShapes);
      }
      const decodeOptions: YoloDecodeOptions = {
        confThreshold: 0.28,
        iouThreshold: 0.45,
        minVehicleWidthPx: 48,
        minPlateHeightPx: 14,
        maxDetections: 20,
        modelSchema: this.modelSchema
      };
      const decoded: NativeDecodeResult = NativeVisionBridge.decodeRawHeadsWithDiagnostics(
        headBuffers,
        headShapes,
        srcWidth,
        srcHeight,
        this.inputWidth,
        this.inputHeight,
        this.modelSchema,
        decodeOptions
      );
      if (decoded.diagnostics.isDegenerate) {
        decoded.diagnostics.reason = `${decoded.diagnostics.reason}(${this.formatInputSpec()},o=${outputs.length})`;
      }
      const finalDetections = this.isJointModelActive()
        ? associatePlatesToVehicles(decoded.detections)
        : decoded.detections;
      return {
        detections: finalDetections,
        diagnostics: decoded.diagnostics,
        usedNativeDecode: decoded.usedNative
      };
    }

    const rawOutputBuffer = outputs[0].getData();
    const outputShape = outputs[0].shape;
    if (!this.schemaFromMeta) {
      this.modelSchema = inferSchemaFromSingleHeadShape(outputShape);
    }
    const decodeOptions: YoloDecodeOptions = {
      confThreshold: 0.28,
      iouThreshold: 0.45,
      minVehicleWidthPx: 48,
      minPlateHeightPx: 14,
      maxDetections: 20,
      modelSchema: this.modelSchema
    };
    const decoded: NativeDecodeResult = NativeVisionBridge.decodeSingleHeadWithDiagnostics(
      rawOutputBuffer,
      outputShape,
      srcWidth,
      srcHeight,
      this.inputWidth,
      this.inputHeight,
      this.modelSchema,
      decodeOptions
    );
    if (decoded.diagnostics.isDegenerate) {
      decoded.diagnostics.reason = `${decoded.diagnostics.reason}(${this.formatInputSpec()},o=${outputs.length})`;
    }
    const finalDetections = this.isJointModelActive()
      ? associatePlatesToVehicles(decoded.detections)
      : decoded.detections;

    return {
      detections: finalDetections,
      diagnostics: decoded.diagnostics,
      usedNativeDecode: decoded.usedNative
    };
  }

  private async tryLoadSchemaFromMeta(modelRawfilePath: string): Promise<void> {
    if (!modelRawfilePath.endsWith('.ms')) {
      return;
    }
    const metaPath = `${modelRawfilePath.slice(0, -3)}.meta.json`;
    try {
      const bytes = await this.context.resourceManager.getRawFileContent(metaPath);
      let text = '';
      for (let i = 0; i < bytes.length; i++) {
        text += String.fromCharCode(bytes[i]);
      }
      const parsed = JSON.parse(text) as ModelMetaHint;
      if (parsed && parsed.modelSchema) {
        if (parsed.modelSchema === 'JOINT_2') {
          this.modelSchema = ModelClassSchema.JOINT_2;
          this.schemaFromMeta = true;
        } else if (parsed.modelSchema === 'JOINT_5') {
          this.modelSchema = ModelClassSchema.JOINT_5;
          this.schemaFromMeta = true;
        } else if (parsed.modelSchema === 'PLATE_1') {
          this.modelSchema = ModelClassSchema.PLATE_1;
          this.schemaFromMeta = true;
        } else if (parsed.modelSchema === 'COCO_80') {
          this.modelSchema = ModelClassSchema.COCO_80;
          this.schemaFromMeta = true;
        }
      }
    } catch (_ignore) {
      // 无元信息文件时回退为运行期张量形状自动推断
    }
  }

  private formatInputSpec(): string {
    const layout = this.isNhwc ? 'NHWC' : 'NCHW';
    const dt = this.inputExpectsFp16 ? '16' : '32';
    return `${layout}${this.inputWidth}f${dt}`;
  }

  private async fallbackToCpuOnRuntimeError(reason: string): Promise<void> {
    if (!this.loadedModelPath) {
      return;
    }
    this.model = undefined;
    const modelBuffer = await this.loadModelBufferFromRawfile(this.loadedModelPath);
    const cpuModel = await this.loadCpuModelFromBuffer(modelBuffer);
    this.model = cpuModel;
    this.usingNnrt = false;
    this.backendLabel = 'CPU-FP16(自动回退)';
    this.nnrtFallbackReason = reason.slice(0, 24);
    this.inspectInputShape(cpuModel);
  }

  private async loadModelBufferFromRawfile(modelRawfilePath: string): Promise<ArrayBuffer> {
    try {
      const rawBytes = await this.context.resourceManager.getRawFileContent(modelRawfilePath);
      return rawBytes.buffer.slice(
        rawBytes.byteOffset,
        rawBytes.byteOffset + rawBytes.byteLength
      );
    } catch (error) {
      const err = error as BusinessError;
      throw new CarPalError(
        CarPalErrorCode.ERR_MODEL_LOAD_FAILED,
        `读取 rawfile 模型失败 (${modelRawfilePath}): ${err.message}`
      );
    }
  }

  private async loadCpuModelFromBuffer(modelBuffer: ArrayBuffer): Promise<mindSporeLite.Model> {
    try {
      const cpuContext = this.buildCpuContext();
      return await mindSporeLite.loadModelFromBuffer(modelBuffer, cpuContext);
    } catch (cpuError) {
      const cErr = cpuError as BusinessError;
      throw new CarPalError(
        CarPalErrorCode.ERR_MODEL_LOAD_FAILED,
        `MindSpore 模型初始化失败 (${cErr.code}): ${cErr.message}`
      );
    }
  }

  private buildNnrtContext(): mindSporeLite.Context | null {
    const devices = mindSporeLite.getAllNNRTDeviceDescriptions();
    if (!devices || devices.length === 0) {
      this.nnrtDeviceInfo = '无NPU设备';
      return null;
    }

    let selectedDevice: mindSporeLite.NNRTDeviceDescription = devices[0];
    let foundAccelerator = false;
    for (let i = 0; i < devices.length; i++) {
      if (devices[i].deviceType() === mindSporeLite.NNRTDeviceType.NNRTDEVICE_ACCELERATOR) {
        selectedDevice = devices[i];
        foundAccelerator = true;
        break;
      }
    }

    const devId = selectedDevice.deviceID();
    this.nnrtDeviceInfo = foundAccelerator ? 'NPU' : 'NNRt';
    hilog.info(
      DOMAIN,
      TAG,
      '选定 NNRt 设备: %{public}s (deviceID=%{public}s)',
      this.nnrtDeviceInfo,
      devId.toString()
    );

    const msContext: mindSporeLite.Context = {};
    msContext.target = ['nnrt', 'cpu'];
    msContext.nnrt = {
      deviceID: devId,
      performanceMode: mindSporeLite.PerformanceMode.PERFORMANCE_HIGH,
      priority: mindSporeLite.Priority.PRIORITY_HIGH
    };
    msContext.cpu = {
      threadNum: 2,
      threadAffinityMode: mindSporeLite.ThreadAffinityMode.NO_AFFINITIES,
      precisionMode: 'preferred_fp16'
    };
    return msContext;
  }

  private buildCpuContext(): mindSporeLite.Context {
    const msContext: mindSporeLite.Context = {};
    msContext.target = ['cpu'];
    msContext.cpu = {
      threadNum: 4,
      threadAffinityMode: mindSporeLite.ThreadAffinityMode.BIG_CORES_FIRST,
      precisionMode: 'preferred_fp16'
    };
    return msContext;
  }

  private inspectInputShape(model: mindSporeLite.Model): void {
    const inputs = model.getInputs();
    if (!inputs || inputs.length === 0) {
      return;
    }
    const shape = inputs[0].shape;
    let totalElements = shape && shape.length > 0 ? 1 : 0;
    if (shape && shape.length > 0) {
      for (let i = 0; i < shape.length; i++) {
        totalElements *= shape[i];
      }
    }
    if (shape && shape.length === 4) {
      if (shape[3] === 3) {
        this.isNhwc = true;
        this.inputHeight = shape[1] > 0 ? shape[1] : DEFAULT_INPUT_SIZE;
        this.inputWidth = shape[2] > 0 ? shape[2] : DEFAULT_INPUT_SIZE;
      } else {
        this.isNhwc = false;
        this.inputHeight = shape[2] > 0 ? shape[2] : DEFAULT_INPUT_SIZE;
        this.inputWidth = shape[3] > 0 ? shape[3] : DEFAULT_INPUT_SIZE;
      }
    }

    this.inputExpectsFp16 = false;
    try {
      const inputBuf = inputs[0].getData();
      if (totalElements > 0 && inputBuf.byteLength === totalElements * 2) {
        this.inputExpectsFp16 = true;
      }
    } catch (_ignore) {
      this.inputExpectsFp16 = false;
    }
  }
}
