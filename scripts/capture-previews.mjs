#!/usr/bin/env node
/**
 * capture-previews.mjs — Deterministic HUD-free WebP homepage preview capture.
 *
 * Uses native `interstellar-desktop --export-parity` to render clean composited
 * frames (no HUD or Show UI pill) and encodes `home/previews/<sim>.webp`.
 *
 * Usage:
 *   node scripts/capture-previews.mjs --sims supernova,tde
 *   node scripts/capture-previews.mjs --all --width 960 --height 540
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { SIMULATORS, resolveSimByAlias } from '../shared/simRegistry.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');

function newestSourceMtimeMs() {
  let maxMtime = 0;
  const walk = (dir) => {
    if (!fs.existsSync(dir)) return;
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        if (entry.name === 'target' || entry.name === 'screenshots') continue;
        walk(full);
      } else if (
        entry.name.endsWith('.rs') ||
        entry.name.endsWith('.wgsl') ||
        entry.name === 'Cargo.toml'
      ) {
        const mtime = fs.statSync(full).mtimeMs;
        if (mtime > maxMtime) maxMtime = mtime;
      }
    }
  };
  walk(path.join(REPO_ROOT, 'desktop', 'src'));
  walk(path.join(REPO_ROOT, 'shared', 'shaders'));
  walk(path.join(REPO_ROOT, 'sims'));
  const cargoToml = path.join(REPO_ROOT, 'desktop', 'Cargo.toml');
  if (fs.existsSync(cargoToml)) {
    maxMtime = Math.max(maxMtime, fs.statSync(cargoToml).mtimeMs);
  }
  return maxMtime;
}

export function resolveFreshDesktopBinary({ buildIfStale = true } = {}) {
  const candidates = [
    path.join(REPO_ROOT, 'desktop/target/release/interstellar-desktop'),
    path.join(REPO_ROOT, 'desktop/target/debug/interstellar-desktop'),
  ].filter((p) => fs.existsSync(p));

  candidates.sort((a, b) => fs.statSync(b).mtimeMs - fs.statSync(a).mtimeMs);
  const srcMtime = newestSourceMtimeMs();

  if (candidates.length > 0) {
    const newest = candidates[0];
    const binMtime = fs.statSync(newest).mtimeMs;
    if (binMtime >= srcMtime || !buildIfStale) {
      if (binMtime < srcMtime) {
        console.warn(`[warn] Desktop binary ${newest} is older than recent source changes.`);
      }
      return newest;
    }
    console.log('[capture-previews] Rebuilding debug desktop binary (sources modified)...');
  } else {
    console.log('[capture-previews] Building desktop binary...');
  }

  execFileSync('cargo', ['build', '--manifest-path', 'desktop/Cargo.toml'], {
    cwd: REPO_ROOT,
    stdio: 'inherit',
  });
  const builtDebug = path.join(REPO_ROOT, 'desktop/target/debug/interstellar-desktop');
  if (!fs.existsSync(builtDebug)) {
    throw new Error('Failed to locate built interstellar-desktop binary');
  }
  return builtDebug;
}

function encodeWebpFromPng(pngPath, webpPath, quality = 86) {
  try {
    execFileSync(
      'python3',
      [
        '-c',
        'import sys; from PIL import Image; Image.open(sys.argv[1]).convert("RGB").save(sys.argv[2], format="WEBP", quality=int(sys.argv[3]), method=6)',
        pngPath,
        webpPath,
        String(quality),
      ],
      { stdio: 'pipe' }
    );
    return 'pillow';
  } catch {
    // fallback to ffmpeg
  }
  execFileSync(
    'ffmpeg',
    ['-y', '-loglevel', 'error', '-i', pngPath, '-c:v', 'libwebp', '-q:v', String(quality), webpPath],
    { stdio: 'inherit' }
  );
  return 'ffmpeg';
}

function parseArgs(argv) {
  const opts = {
    sims: ['supernova', 'tde'],
    width: 960,
    height: 540,
    quality: 86,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if ((a === '--sims' || a === '--sim') && argv[i + 1]) {
      const raw = argv[++i].trim();
      if (raw === 'all') {
        opts.sims = SIMULATORS.map((s) => s.id);
      } else {
        opts.sims = raw
          .split(',')
          .map((tok) => resolveSimByAlias(tok.trim())?.id || tok.trim())
          .filter(Boolean);
      }
    } else if (a === '--all') {
      opts.sims = SIMULATORS.map((s) => s.id);
    } else if (a === '--width' && argv[i + 1]) {
      opts.width = Number(argv[++i]) || 960;
    } else if (a === '--height' && argv[i + 1]) {
      opts.height = Number(argv[++i]) || 540;
    } else if (a === '--quality' && argv[i + 1]) {
      opts.quality = Number(argv[++i]) || 86;
    } else if (a === '-h' || a === '--help') {
      console.log('Usage: node scripts/capture-previews.mjs [--sims supernova,tde | --all] [--width 960] [--height 540] [--quality 86]');
      process.exit(0);
    }
  }
  return opts;
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  const binary = resolveFreshDesktopBinary({ buildIfStale: true });
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'interstellar-previews-'));
  const previewsDir = path.join(REPO_ROOT, 'home', 'previews');
  fs.mkdirSync(previewsDir, { recursive: true });

  try {
    execFileSync(
      binary,
      [
        '--export-parity',
        tmpDir,
        '--sim',
        opts.sims.join(','),
        '--width',
        String(opts.width),
        '--height',
        String(opts.height),
      ],
      { cwd: REPO_ROOT, stdio: 'inherit' }
    );

    for (const id of opts.sims) {
      const pngPath = path.join(tmpDir, `${id}.png`);
      if (!fs.existsSync(pngPath)) {
        throw new Error(`Missing exported PNG for ${id}: ${pngPath}`);
      }
      const webpPath = path.join(previewsDir, `${id}.webp`);
      const encoderUsed = encodeWebpFromPng(pngPath, webpPath, opts.quality);
      const sizeKb = (fs.statSync(webpPath).size / 1024).toFixed(1);
      console.log(`[capture-previews] Wrote home/previews/${id}.webp (${opts.width}x${opts.height}, ${sizeKb} KiB via ${encoderUsed})`);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

const isEntrypoint =
  process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;
if (isEntrypoint) {
  main();
}
