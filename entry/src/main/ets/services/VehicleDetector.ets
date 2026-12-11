import { common } from '@kit.AbilityKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { image } from '@kit.ImageKit';
import { mindSporeLite } from '@kit.MindSporeLiteKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { CarPalError, CarPalErrorCode, DetectionResult } from '../models/CarPalTypes';
import { preprocessPixelsToYoloInput } from '../utils/VisionGeometry';
import { decodeYoloOutput } from '../utils/YoloPostProcessor';
import { IVehicleDetector } from './ServiceContracts';

const DOMAIN = 0x0001;
const TAG = 'CarPalVehicleDetector';
const DEFAULT_INPUT_SIZE = 640;

/**
 * 基于 MindSpore Lite + NNRt 的端侧轻量化车辆检测器。
 * - 优先尝试 `['nnrt', 'cpu']` 调度 NPU 加速；
 * - 若设备 NNRt 不支持模型内特定算子，自动回退至纯 `['cpu']` 上下文保证可用性。
 */
export class VehicleDetector implements IVehicleDetector {
  private readonly context: common.Context;
  private model: mindSporeLite.Model | undefined = undefined;
  private inputWidth: number = DEFAULT_INPUT_SIZE;
  private inputHeight: number = DEFAULT_INPUT_SIZE;
  private isNhwc: boolean = false;
  private isJointModel: boolean = false;
  private backendLabel: string = '未加载';

  constructor(context: common.Context, isJointModel: boolean = false) {
    this.context = context;
    this.isJointModel = isJointModel;
  }

  isReady(): boolean {
    return this.model !== undefined;
  }

  getBackendLabel(): string {
    return this.backendLabel;
  }

  async init(modelRawfilePath: string): Promise<void> {
    await this.release();

    let modelBuffer: ArrayBuffer;
    try {
      const rawBytes = await this.context.resourceManager.getRawFileContent(modelRawfilePath);
      modelBuffer = rawBytes.buffer.slice(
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

    let loadedModel: mindSporeLite.Model | undefined = undefined;
    try {
      const nnrtContext = this.buildNnrtContext();
      loadedModel = await mindSporeLite.loadModelFromBuffer(modelBuffer, nnrtContext);
      this.backendLabel = 'NNRt/NPU';
    } catch (nnrtError) {
      const err = nnrtError as BusinessError;
      hilog.warn(
        DOMAIN,
        TAG,
        'NNRt 加载失败，自动回退 CPU 推理 code=%{public}d msg=%{public}s',
        err.code,
        err.message
      );
      try {
        const cpuContext = this.buildCpuContext();
        loadedModel = await mindSporeLite.loadModelFromBuffer(modelBuffer, cpuContext);
        this.backendLabel = 'CPU(回退)';
      } catch (cpuError) {
        const cErr = cpuError as BusinessError;
        throw new CarPalError(
          CarPalErrorCode.ERR_MODEL_LOAD_FAILED,
          `MindSpore 模型初始化失败 (${cErr.code}): ${cErr.message}`
        );
      }
    }

    this.model = loadedModel;
    this.inspectInputShape(loadedModel);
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

    const bufferSize = srcWidth * srcHeight * 4;
    const pixelBuffer = new ArrayBuffer(bufferSize);
    await pixelMap.readPixelsToBuffer(pixelBuffer);
    const pixels = new Uint8Array(pixelBuffer);
    const isBgra = imageInfo.pixelFormat === image.PixelMapFormat.BGRA_8888;

    const prepared = preprocessPixelsToYoloInput(
      pixels,
      srcWidth,
      srcHeight,
      this.inputWidth,
      this.inputHeight,
      isBgra,
      this.isNhwc
    );

    const inputs = this.model.getInputs();
    if (!inputs || inputs.length === 0) {
      return [];
    }
    inputs[0].setData(prepared.data.buffer);

    const outputs = await this.model.predict(inputs);
    if (!outputs || outputs.length === 0) {
      return [];
    }

    const rawOutputBuffer = outputs[0].getData();
    const outputFloat = new Float32Array(rawOutputBuffer);
    const outputShape = outputs[0].shape;

    return decodeYoloOutput(outputFloat, outputShape, prepared.transform, {
      confThreshold: 0.35,
      iouThreshold: 0.45,
      minVehicleWidthPx: 100,
      minPlateHeightPx: 16,
      maxDetections: 20,
      isJointModel: this.isJointModel
    });
  }

  async release(): Promise<void> {
    this.model = undefined;
    this.backendLabel = '未加载';
  }

  private buildNnrtContext(): mindSporeLite.Context {
    const msContext: mindSporeLite.Context = {};
    msContext.target = ['nnrt', 'cpu'];
    msContext.nnrt = {};
    const devices = mindSporeLite.getAllNNRTDeviceDescriptions();
    if (devices && devices.length > 0) {
      msContext.nnrt.deviceID = devices[0].deviceID();
    }
    msContext.cpu = {
      threadNum: 2,
      threadAffinityMode: mindSporeLite.ThreadAffinityMode.NO_AFFINITIES
    };
    return msContext;
  }

  private buildCpuContext(): mindSporeLite.Context {
    const msContext: mindSporeLite.Context = {};
    msContext.target = ['cpu'];
    msContext.cpu = {
      threadNum: 4,
      threadAffinityMode: mindSporeLite.ThreadAffinityMode.BIG_CORES_FIRST
    };
    return msContext;
  }

  private inspectInputShape(model: mindSporeLite.Model): void {
    const inputs = model.getInputs();
    if (!inputs || inputs.length === 0) {
      return;
    }
    const shape = inputs[0].shape;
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
  }
}
