export const preprocessBgraToYolo: (
  srcPixels: Uint8Array,
  srcW: number,
  srcH: number,
  inputW: number,
  inputH: number,
  isBgra: boolean,
  isNhwc: boolean,
  outputFp16: boolean,
  outBuffer?: ArrayBuffer
) => ArrayBuffer | undefined;

export const preprocessNv21ToYolo: (
  nv21Bytes: Uint8Array,
  srcW: number,
  srcH: number,
  rowStride: number,
  rotationDeg: number,
  inputW: number,
  inputH: number,
  isNhwc: boolean,
  outputFp16: boolean,
  outBuffer?: ArrayBuffer
) => ArrayBuffer | undefined;

export const decodeYoloRawHeads: (
  headBuffers: ArrayBuffer[],
  headShapes: number[][],
  srcW: number,
  srcH: number,
  inputW: number,
  inputH: number,
  schemaCode: number,
  confThreshold: number,
  iouThreshold: number,
  minVehicleWidthPx: number,
  minPlateHeightPx: number,
  maxDetections: number
) => Float32Array | undefined;

export const decodeYoloSingleHead: (
  outputBuffer: ArrayBuffer,
  shape: number[],
  srcW: number,
  srcH: number,
  inputW: number,
  inputH: number,
  schemaCode: number,
  confThreshold: number,
  iouThreshold: number,
  minVehicleWidthPx: number,
  minPlateHeightPx: number,
  maxDetections: number
) => Float32Array | undefined;

export const extractCompactOcrRgba: (
  bgraPixels: Uint8Array,
  frameW: number,
  frameH: number,
  left: number,
  top: number,
  right: number,
  bottom: number,
  maxRawSide: number,
  padPx: number,
  targetMinW: number,
  targetMinH: number,
  maxOutSide: number,
  enhanceContrast: boolean,
  outMeta: Float32Array
) => Uint8Array | null;
