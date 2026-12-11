import { common } from '@kit.AbilityKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { image } from '@kit.ImageKit';
import { mindSporeLite } from '@kit.MindSporeLiteKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { CarPalError, CarPalErrorCode, DetectionResult } from '../models/CarPalTypes';
import { preprocessPixelsToYoloInput, YoloInputTensorData } from '../utils/VisionGeometry';
import {
  analyzeYoloOutput,
  analyzeYoloRawHeads,
  decodeYoloOutput,
  decodeYoloOutputBuffer,
  decodeYoloRawHeads,
  encodeFloat32ToFloat16,
  RawYoloHeadTensor,
  YoloDecodeOptions,
  YoloOutputDiagnostics
} from '../utils/YoloPostProcessor';
import { IVehicleDetector } from './ServiceContracts';

const DOMAIN = 0x0001;
const TAG = 'CarPalVehicleDetector';
const DEFAULT_INPUT_SIZE = 640;

interface PredictRunResult {
  detections: DetectionResult[];
  diagnostics: YoloOutputDiagnostics;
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
  private isJointModel: boolean = false;
  private backendLabel: string = '未加载';
  private loadedModelPath: string = '';
  private usingNnrt: boolean = false;
  private nnrtDeviceInfo: string = '';
  private nnrtFallbackReason: string = '';
  private lastDiagnosticSummary: string = '模型未初始化';

  constructor(context: common.Context, isJointModel: boolean = false) {
    this.context = context;
    this.isJointModel = isJointModel;
  }

  isReady(): boolean {
    return this.model !== undefined;
  }

  isUsingNnrt(): boolean {
    return this.usingNnrt;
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

    const prepared = preprocessPixelsToYoloInput(
      pixels,
      srcWidth,
      srcHeight,
      this.inputWidth,
      this.inputHeight,
      true,
      this.isNhwc
    );

    let runResult: PredictRunResult | undefined = undefined;
    let firstErrorReason = '';

    try {
      runResult = await this.runModelPredict(prepared);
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
      const cpuPrepared = preprocessPixelsToYoloInput(
        pixels,
        srcWidth,
        srcHeight,
        this.inputWidth,
        this.inputHeight,
        true,
        this.isNhwc
      );
      runResult = await this.runModelPredict(cpuPrepared);
    }

    if (!runResult) {
      return [];
    }

    const diag = runResult.diagnostics;
    const maxScorePct = Math.round(diag.maxVehicleScore * 100);
    const suffix = diag.isDegenerate ? ` (${diag.reason})` : '';
    const fallbackNote = this.nnrtFallbackReason
      ? ` [回退:${this.nnrtFallbackReason}]`
      : '';
    this.lastDiagnosticSummary =
      `[${this.backendLabel}] 帧${srcWidth}x${srcHeight}(fmt=${pixelFormat}) ` +
      `检出${runResult.detections.length}车 最高${maxScorePct}%${suffix}${fallbackNote}`;

    return runResult.detections;
  }

  async release(): Promise<void> {
    this.model = undefined;
    this.usingNnrt = false;
    this.backendLabel = '未加载';
  }

  private async runModelPredict(prepared: YoloInputTensorData): Promise<PredictRunResult> {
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
        }
      };
    }

    if (this.inputExpectsFp16) {
      const fp16Input = encodeFloat32ToFloat16(prepared.data);
      inputs[0].setData(fp16Input.buffer);
    } else {
      inputs[0].setData(prepared.data.buffer);
    }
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
        }
      };
    }

    const decodeOptions: YoloDecodeOptions = {
      confThreshold: 0.28,
      iouThreshold: 0.45,
      minVehicleWidthPx: 48,
      minPlateHeightPx: 16,
      maxDetections: 20,
      isJointModel: this.isJointModel
    };

    if (outputs.length >= 6) {
      const rawHeads: RawYoloHeadTensor[] = [];
      for (let i = 0; i < outputs.length; i++) {
        const outTensor = outputs[i];
        const shape = outTensor.shape;
        const floatBuf = decodeYoloOutputBuffer(outTensor.getData(), shape);
        rawHeads.push({
          data: floatBuf,
          shape: shape
        });
      }
      const rawDiag = analyzeYoloRawHeads(rawHeads, this.isJointModel);
      const rawDetections = decodeYoloRawHeads(rawHeads, prepared.transform, decodeOptions);
      if (rawDiag.isDegenerate) {
        rawDiag.reason = `${rawDiag.reason}(${this.formatInputSpec()},o=${outputs.length})`;
      }
      return {
        detections: rawDetections,
        diagnostics: rawDiag
      };
    }

    const rawOutputBuffer = outputs[0].getData();
    const outputShape = outputs[0].shape;
    const outputFloat = decodeYoloOutputBuffer(rawOutputBuffer, outputShape);
    const diagnostics = analyzeYoloOutput(outputFloat, outputShape, this.isJointModel);
    if (diagnostics.isDegenerate) {
      diagnostics.reason = `${diagnostics.reason}(${this.formatInputSpec()},o=${outputs.length})`;
    }

    const detections = decodeYoloOutput(outputFloat, outputShape, prepared.transform, decodeOptions);

    return {
      detections: detections,
      diagnostics: diagnostics
    };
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
