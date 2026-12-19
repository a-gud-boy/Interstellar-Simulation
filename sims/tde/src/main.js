/**
 * main.js — Tidal Disruption Event entrypoint wired to shared/engine/SimAppShell.js.
 */

import { PRESETS, createInitialState, getPresetById } from './engine/Presets.js';
import { CameraController } from './engine/CameraController.js';
import { computeTdeTelemetry } from './engine/Physics.js';
import { Renderer } from './engine/Renderer.js';
import { createHUD } from './ui/ControlsHUD.js';
import {
  createSimApp,
  resetRendererAccumulationCompat,
} from '../../../shared/engine/SimAppShell.js';

async function bootstrap() {
  let sweeping = false;
  let sweepSyncAccum = 0;

  const app = await createSimApp({
    simId: 'tde',
    logPrefix: '[TDE]',
    canvasId: 'tde-canvas',
    screenshotPrefix: 'tde',
    presets: PRESETS,
    getPresetById,
    createInitialState,
    createHUD,
    Renderer,
    loadingMessage: 'Initializing WebGPU & baking 3D tidal plasma volume…',
    createCamera: (canvas, initialCamera, ctx) =>
      new CameraController(canvas, initialCamera, {
        onResetRequest: () => ctx.handleAction('resetCamera'),
      }),
    updateCamera: (camera, dt, state) => {
      camera.update(dt, { paused: state.paused, autoOrbit: state.autoOrbit });
    },
    buildTelemetry: ({ state, renderer, fpsSmoothed }) => {
      const tel = computeTdeTelemetry(state);
      return {
        ...tel,
        fps: fpsSmoothed,
        samples: renderer ? renderer.sampleCount : 0,
        rendererName: renderer ? renderer.rendererName : 'Unavailable',
      };
    },
    onPresetSelect: () => {
      sweeping = false;
    },
    onExtraAction: (actionName, _payload, ctx) => {
      if (actionName === 'disruptEvolve') {
        sweeping = true;
        sweepSyncAccum = 0;
        ctx.state.paused = false;
        ctx.state.tdePhase = 0.06;
        ctx.hud?.syncState({ paused: false, tdePhase: 0.06, sweeping: true });
        resetRendererAccumulationCompat(ctx.renderer, true);
        return true;
      }
      return false;
    },
    onKeyDown: (e, _ctx, handleAction) => {
      if (e.code === 'KeyT') {
        e.preventDefault();
        handleAction('disruptEvolve');
        return true;
      }
      return false;
    },
    onTick: (dt, ctx) => {
      if (!ctx.state.paused) {
        ctx.simTime += dt;
        if (sweeping) {
          ctx.state.tdePhase = Math.min(0.98, (ctx.state.tdePhase || 0.06) + dt * 0.095);
          sweepSyncAccum += dt;
          if (ctx.state.tdePhase >= 0.98) {
            sweeping = false;
            sweepSyncAccum = 0;
            ctx.hud?.syncState({ tdePhase: ctx.state.tdePhase, sweeping: false });
          } else if (sweepSyncAccum >= 0.085) {
            sweepSyncAccum = 0;
            ctx.hud?.syncState({ tdePhase: ctx.state.tdePhase, sweeping: true });
          }
        }
      }
      const isMotion = Boolean(
        !ctx.state.paused && ((ctx.state.flowSpeed || 0) > 0 || sweeping)
      );
      return { forceComposite: false, dt: ctx.state.paused ? 0 : dt, isMotion };
    },
    extraApi: (_ctx, { selectPreset }) => ({
      applyPreset(id, instant = true) {
        return selectPreset(id, { instant: Boolean(instant) });
      },
      triggerDisruptSweep() {
        app?.handleAction?.('disruptEvolve');
      },
    }),
    onReady: ({ api }) => {
      window.__TDE__ = api;
    },
  });

  if (app) {
    window.__TDE__ = app.api;
  }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrap, { once: true });
} else {
  bootstrap();
}
