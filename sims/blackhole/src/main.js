/**
 * main.js — Gargantua entry point wired to shared SimAppShell.js:
 *  - WebGPU rendering, 4K sky loading, HUD & keyboard shortcuts
 *  - Programmatic inspection and verification API on window.__GARGANTUA__
 */

import { PRESETS, createInitialState, getPresetById } from './engine/Presets.js';
import { CameraController } from './engine/CameraController.js';
import { Renderer } from './engine/Renderer.js';
import { createHUD } from './ui/ControlsHUD.js';
import { createSimApp } from '../../../shared/engine/SimAppShell.js';

async function bootstrap() {
  await createSimApp({
    simId: 'blackhole',
    logPrefix: '[Gargantua]',
    canvasId: 'blackhole-canvas',
    screenshotPrefix: 'gargantua',
    presets: PRESETS,
    getPresetById,
    createInitialState,
    createHUD,
    Renderer,
    loadingMessage: 'Initializing WebGPU & baking 3D volumetric plasma…',
    createCamera: (canvas, initialCamera, ctx) =>
      new CameraController(canvas, initialCamera, {
        onResetRequest: () => ctx.handleAction('resetCamera'),
      }),
    buildTelemetry: ({ state, camera, renderer, fpsSmoothed }) => {
      const kerr = camera
        ? camera.getRelativisticTelemetry(state.spin)
        : {
            rOverM: 25.0,
            rOverRs: 12.5,
            iscoR: 1.24,
            horizonR: 1.06,
            timeDilation: 1.04,
            orbitalVelocityC: 0.2,
            shadowAngularDeg: 22.0,
          };

      return {
        fps: fpsSmoothed,
        samples: renderer ? renderer.sampleCount : 0,
        rOverM: kerr.rOverM,
        rOverRs: kerr.rOverRs,
        iscoR: kerr.iscoR,
        horizonR: kerr.horizonR,
        timeDilation: kerr.timeDilation,
        orbitalVelocityC: kerr.orbitalVelocityC,
        shadowAngularDeg: kerr.shadowAngularDeg,
        rendererName: renderer ? renderer.rendererName : 'Unavailable',
      };
    },
    onReady: ({ api }) => {
      window.__GARGANTUA__ = api;
    },
  });
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrap, { once: true });
} else {
  bootstrap();
}
