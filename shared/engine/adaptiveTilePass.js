/**
 * adaptiveTilePass.js — Shared 8x8 tile classifier & indirect-dispatch worklist
 * helper for compute ray-marching + dispatchWorkgroupsIndirect refinement.
 */

import { TILE_CLASSIFY_WGSL } from '../shaders/common.wgsl.js';

export const ADAPTIVE_TILE_SIZE = 8;

export const DEFAULT_ADAPTIVE_TILE_CONFIG = Object.freeze({
  contrastThreshold: 0.14,
  curvatureThreshold: 0.30,
  gradThreshold: 0.075,
});

export class AdaptiveTilePass {
  constructor(device, options = {}) {
    this.device = device;
    this.contrastThreshold =
      Number.isFinite(Number(options.contrastThreshold))
        ? Number(options.contrastThreshold)
        : DEFAULT_ADAPTIVE_TILE_CONFIG.contrastThreshold;
    this.curvatureThreshold =
      Number.isFinite(Number(options.curvatureThreshold))
        ? Number(options.curvatureThreshold)
        : DEFAULT_ADAPTIVE_TILE_CONFIG.curvatureThreshold;
    this.gradThreshold =
      Number.isFinite(Number(options.gradThreshold))
        ? Number(options.gradThreshold)
        : DEFAULT_ADAPTIVE_TILE_CONFIG.gradThreshold;

    this.bgl = null;
    this.pipeline = null;
    this.uniformBuf = null;
    this.resetSrcBuf = null;
    this.dispatchArgsBuf = null;
    this.tileWorklistBuf = null;
    this.classifyBg = null;

    this.width = 0;
    this.height = 0;
    this.tilesX = 0;
    this.tilesY = 0;
    this.totalTiles = 0;
    this.worklistCapacity = 0;

    this._uboData = new ArrayBuffer(32);
    this._uboU32 = new Uint32Array(this._uboData, 0, 4);
    this._uboF32 = new Float32Array(this._uboData, 16, 4);
  }

  get dispatchArgsBuffer() {
    return this.dispatchArgsBuf;
  }

  get tileWorklistBuffer() {
    return this.tileWorklistBuf;
  }

  async init(compileModule) {
    const device = this.device;
    const mod = await compileModule('tileClassify', TILE_CLASSIFY_WGSL, true);

    this.bgl = device.createBindGroupLayout({
      label: 'adaptive-tile-classify-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    if (mod) {
      this.pipeline = device.createComputePipeline({
        label: 'adaptive-tile-classify-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.bgl] }),
        compute: { module: mod, entryPoint: 'cs_main' },
      });
    }

    this.uniformBuf = device.createBuffer({
      label: 'adaptive-tile-ubo',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.resetSrcBuf = device.createBuffer({
      label: 'adaptive-tile-reset-src',
      size: 16,
      usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.resetSrcBuf, 0, new Uint32Array([0, 1, 1, 0]));

    this.dispatchArgsBuf = device.createBuffer({
      label: 'adaptive-tile-dispatch-args',
      size: 16,
      usage:
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    });
    device.queue.writeBuffer(this.dispatchArgsBuf, 0, new Uint32Array([0, 1, 1, 0]));

    return Boolean(this.pipeline);
  }

  resize(width, height, sceneView) {
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    const tilesX = Math.max(1, Math.ceil(w / ADAPTIVE_TILE_SIZE));
    const tilesY = Math.max(1, Math.ceil(h / ADAPTIVE_TILE_SIZE));
    const totalTiles = Math.max(1, tilesX * tilesY);

    if (!this.tileWorklistBuf || totalTiles > this.worklistCapacity) {
      this.tileWorklistBuf?.destroy?.();
      this.worklistCapacity = totalTiles;
      this.tileWorklistBuf = this.device.createBuffer({
        label: `adaptive-tile-worklist-${totalTiles}`,
        size: totalTiles * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
    }

    this.width = w;
    this.height = h;
    this.tilesX = tilesX;
    this.tilesY = tilesY;
    this.totalTiles = totalTiles;

    this._uboU32[0] = w;
    this._uboU32[1] = h;
    this._uboU32[2] = tilesX;
    this._uboU32[3] = totalTiles;
    this._uboF32[0] = this.contrastThreshold;
    this._uboF32[1] = this.curvatureThreshold;
    this._uboF32[2] = this.gradThreshold;
    this._uboF32[3] = 0.0;
    this.device.queue.writeBuffer(this.uniformBuf, 0, this._uboData);

    if (sceneView) {
      this.bindSceneView(sceneView);
    } else {
      this.classifyBg = null;
    }
  }

  setThresholds(contrastThreshold, curvatureThreshold, gradThreshold) {
    const c = Number(contrastThreshold);
    const k = Number(curvatureThreshold);
    const g = Number(gradThreshold);
    if (!Number.isFinite(c) || !Number.isFinite(k) || !Number.isFinite(g)) return;
    if (
      Math.abs(c - this.contrastThreshold) < 1e-5 &&
      Math.abs(k - this.curvatureThreshold) < 1e-5 &&
      Math.abs(g - this.gradThreshold) < 1e-5
    ) {
      return;
    }
    this.contrastThreshold = c;
    this.curvatureThreshold = k;
    this.gradThreshold = g;
    if (this.uniformBuf && this.totalTiles > 0) {
      this._uboF32[0] = c;
      this._uboF32[1] = k;
      this._uboF32[2] = g;
      this._uboF32[3] = 0.0;
      this.device.queue.writeBuffer(this.uniformBuf, 16, this._uboF32);
    }
  }

  bindSceneView(sceneView) {
    if (!this.bgl || !this.uniformBuf || !this.dispatchArgsBuf || !this.tileWorklistBuf || !sceneView) {
      this.classifyBg = null;
      return;
    }
    this.classifyBg = this.device.createBindGroup({
      label: 'adaptive-tile-classify-bg',
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: sceneView },
        { binding: 2, resource: { buffer: this.dispatchArgsBuf } },
        { binding: 3, resource: { buffer: this.tileWorklistBuf } },
      ],
    });
  }

  encodeClassify(encoder, opts = {}) {
    if (
      !encoder ||
      !this.pipeline ||
      !this.classifyBg ||
      !this.resetSrcBuf ||
      !this.dispatchArgsBuf ||
      this.totalTiles <= 0
    ) {
      return false;
    }

    encoder.copyBufferToBuffer(this.resetSrcBuf, 0, this.dispatchArgsBuf, 0, 16);

    const ts = opts?.timestampWrites;
    const pass = encoder.beginComputePass({
      label: 'adaptive-tile-classify',
      ...(ts ? { timestampWrites: ts } : {}),
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.classifyBg);
    pass.dispatchWorkgroups(this.tilesX, this.tilesY, 1);
    pass.end();
    return true;
  }

  getMetrics() {
    return {
      enabled: Boolean(this.pipeline),
      tileSize: ADAPTIVE_TILE_SIZE,
      tilesX: this.tilesX,
      tilesY: this.tilesY,
      totalTiles: this.totalTiles,
      contrastThreshold: this.contrastThreshold,
      curvatureThreshold: this.curvatureThreshold,
      gradThreshold: this.gradThreshold,
    };
  }

  async readFlaggedTileCount() {
    if (!this.dispatchArgsBuf) {
      return {
        flaggedTiles: 0,
        totalTiles: this.totalTiles,
        ratio: 0,
      };
    }
    const staging = this.device.createBuffer({
      label: 'adaptive-tile-count-readback',
      size: 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const enc = this.device.createCommandEncoder({ label: 'adaptive-tile-count-copy' });
      enc.copyBufferToBuffer(this.dispatchArgsBuf, 0, staging, 0, 16);
      this.device.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(staging.getMappedRange().slice(0));
      staging.unmap();
      const flaggedTiles = words[0] >>> 0;
      const totalTiles = this.totalTiles;
      return {
        flaggedTiles,
        workgroupY: words[1] >>> 0,
        workgroupZ: words[2] >>> 0,
        totalTiles,
        ratio: totalTiles > 0 ? flaggedTiles / totalTiles : 0,
      };
    } finally {
      staging.destroy();
    }
  }

  dispose() {
    this.uniformBuf?.destroy?.();
    this.resetSrcBuf?.destroy?.();
    this.dispatchArgsBuf?.destroy?.();
    this.tileWorklistBuf?.destroy?.();
    this.uniformBuf = null;
    this.resetSrcBuf = null;
    this.dispatchArgsBuf = null;
    this.tileWorklistBuf = null;
    this.classifyBg = null;
  }
}

export function createAdaptiveTilePass(device, options = {}) {
  return new AdaptiveTilePass(device, options);
}
