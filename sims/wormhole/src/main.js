/**
 * main.js — Wormhole Simulator entry point wired to shared SimAppShell.js:
 *  - WebGPU rendering, Universe A 4K sky loading, HUD & keyboard shortcuts
 *  - Through-throat traversal action (T / button / window.__WORMHOLE__.traverse)
 */

import { PRESETS, createInitialState, getPresetById } from './engine/Presets.js';
import { WormholeCamera } from './engine/CameraController.js';
import { Renderer } from './engine/Renderer.js';
import { loadSkyTextureA } from '../../../shared/assets/skyLoader.js';
import { createHUD } from './ui/ControlsHUD.js';
import { createSimApp } from '../../../shared/engine/SimAppShell.js';

async function bootstrap() {
  await createSimApp({
    simId: 'wormhole',
    logPrefix: '[Wormhole]',
    canvasId: 'wormhole-canvas',
    screenshotPrefix: 'wormhole',
    presets: PRESETS,
    getPresetById,
    createInitialState,
    createHUD,
    Renderer,
    loadingMessage: 'Initializing WebGPU & baking 3D portal vortex noise…',
    createCamera: (canvas, initialCamera, ctx) =>
      new WormholeCamera(canvas, initialCamera, {
        onResetRequest: () => ctx.handleAction('resetCamera'),
      }),
    attachSky: (targetRenderer, generation, ctx) => {
      ctx.hud.setSkyStatus('Procedural Sky');
      const loader = loadSkyTextureA(
        targetRenderer.device,
        (tex, w, h, m) => targetRenderer.generateMipmaps(tex, w, h, m)
      );

      return loader
        .then((result) => {
          if (generation !== ctx.rendererGeneration || targetRenderer._disposed) {
            if (result?.texture) {
              try {
                result.texture.destroy?.();
              } catch {
                // Ignore cleanup errors on disposed device
              }
            }
            return null;
          }
          targetRenderer.setSkyTexture(result);
          ctx.hud.setSkyStatus(result?.isRealMap ? '4K Milky Way' : 'Procedural Sky');
          if (ctx.state.paused && ctx.camera && !targetRenderer._disposed) {
            ctx.renderImmediate({ dt: 0, isMotion: false });
          }
          return result;
        })
        .catch((err) => {
          if (generation === ctx.rendererGeneration && !targetRenderer._disposed) {
            console.warn('[Wormhole] Async sky texture load failed:', err);
            ctx.hud.setSkyStatus('Procedural Sky');
          }
          return null;
        });
    },
    buildTelemetry: ({ state, camera, renderer, fpsSmoothed }) => {
      const wh = camera
        ? camera.getWormholeTelemetry(state)
        : {
            l: 10.5,
            rOfL: 10.5,
            drdl: 0.9,
            region: 'Universe A',
            throatRadius: state.throatRadius ?? 2.0,
            apparentThroatDeg: 22.0,
          };

      return {
        fps: fpsSmoothed,
        samples: renderer ? renderer.sampleCount : 0,
        l: wh.l,
        rOfL: wh.rOfL,
        drdl: wh.drdl,
        region: wh.region,
        throatRadius: wh.throatRadius,
        apparentThroatDeg: wh.apparentThroatDeg,
        rendererName: renderer ? renderer.rendererName : 'Unavailable',
      };
    },
    onExtraAction: (actionName, _payload, ctx) => {
      if (actionName === 'traverse') {
        ctx.camera?.traverse();
        return true;
      }
      return false;
    },
    onKeyDown: (e, _ctx, handleAction) => {
      if (e.code === 'KeyT') {
        e.preventDefault();
        handleAction('traverse');
        return true;
      }
      return false;
    },
    extraApi: (ctx) => ({
      traverse(duration = 3.2) {
        return ctx.camera ? ctx.camera.traverse(duration) : null;
      },
      readAdaptiveTileStats() {
        return ctx.renderer?.readAdaptiveTileStats ? ctx.renderer.readAdaptiveTileStats() : null;
      },
    }),
    onReady: ({ api }) => {
      window.__WORMHOLE__ = api;
    },
  });
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrap, { once: true });
} else {
  bootstrap();
}
